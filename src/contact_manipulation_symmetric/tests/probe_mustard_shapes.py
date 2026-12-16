"""Export native Isaac Sim collision vertices for the mustard USD before cloning."""
import argparse
from pathlib import Path
from probe_independent_reset import AppLauncher


def set_mustard_shape(mesh, limit):
    from pxr import PhysxSchema, UsdPhysics
    if limit == 1:
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr().Set("convexHull")
    elif limit != 32:
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh).CreateMaxConvexHullsAttr().Set(limit)


def dump(path, output, limits=(32, 8, 4, 1)):
    import numpy as np
    from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    data = {}
    for limit in limits:
        root = stage.DefinePrim(f"/World/Test_{limit}")
        root.GetReferences().AddReference(path)
        collider, = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh)]
        set_mustard_shape(collider, limit)
        body, = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        cache = UsdGeom.XformCache()
        mat = np.array(cache.GetLocalToWorldTransform(body)).T
        left, _, right = np.linalg.svd(mat[:3,:3])
        mat[:3,:3] = left @ right
        local = np.linalg.inv(mat) @ np.asarray(cache.GetLocalToWorldTransform(collider)).T
        def transform(x):
            pts = np.asarray(x, dtype=float) @ local[:3,:3].T + local[:3,3]
            return pts[:, [0,2,1]] * [1.,1.,-1.]
        src = transform(UsdGeom.Mesh(collider).GetPointsAttr().Get())
        center = (src.min(0) + src.max(0)) * .5
        data['source'] = src - center
        mesh = UsdGeom.Mesh(collider)
        if set(mesh.GetFaceVertexCountsAttr().Get()) == {3}:
            data['faces'] = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        result = []
        def ready(status, hulls):
            print("COOK", limit, status, len(hulls), flush=True)
            if status == PhysxCollisionRepresentationResult.RESULT_VALID:
                for hull in hulls:
                    result.append(transform([[v[0],v[1],v[2]] for v in hull.vertices]) - center)
        get_physx_cooking_interface().request_convex_collision_representation(
            stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(collider.GetPath().pathString),
            run_asynchronously=False, on_result=ready)
        assert 0 < len(result) <= limit, (limit, len(result))
        for i, points in enumerate(result):
            data[f'hull{limit}_{i}'] = points
        print('EXTENTS',limit, np.ptp(src,axis=0), np.ptp(np.vstack(result),axis=0),flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('xb') as f:
        np.savez_compressed(f, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usd')
    parser.add_argument('--limits', nargs='+', type=int, choices=range(1, 33), default=[32, 8, 4, 1])
    parser.add_argument('--output', type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        from contact_manipulation_symmetric.config.ur5e.scene import ASSET_SPECS
        dump(args.usd or next(s.usd_path for s in ASSET_SPECS if s.name == 'ycb_006_mustard_bottle'),
             args.output, args.limits)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
