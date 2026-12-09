#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double s) const { return {x*s,y*s,z*s}; }
};
static double cross2(Vec a, Vec b) { return a.x*b.y-a.y*b.x; }
static double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
using Vertices=std::array<Vec,8>;
using Polygon=std::vector<Vec>;

static Vertices box(const double* p, Vec shift={0,0,0}) {
    Vertices answer;
    for (int k=0;k<8;k++) answer[k]=Vec{p[3*k],p[3*k+1],p[3*k+2]}+shift;
    return answer;
}
static Polygon hull(const Vertices& input) {
    Vertices points=input;
    std::sort(points.begin(),points.end(),[](Vec a, Vec b){return a.x==b.x ? a.y<b.y : a.x<b.x;});
    Polygon result;
    result.reserve(10);
    for (int direction: {1,-1}) {
        size_t start=result.size();
        for (int k=0;k<8;k++) {
            Vec p=points[direction==1?k:7-k];
            if (result.size()>start &&
                std::hypot(result.back().x-p.x,result.back().y-p.y)<1e-12) continue;
            while (result.size()>=start+2 &&
                   cross2(result.back()-result[result.size()-2],p-result.back())<=1e-13) {
                result.pop_back();
            }
            result.push_back(p);
        }
        result.pop_back();
    }
    for (Vec& v:result) v.z=0;
    return result;
}
static double area(const Polygon& p) {
    double sum=0;
    for (size_t k=1;k+1<p.size();k++) sum+=cross2(p[k]-p[0],p[k+1]-p[0]);
    return std::abs(sum)*.5;
}
static Polygon clip(Polygon points, const Polygon& boundary) {
    for(size_t k=0;k<boundary.size() && !points.empty();k++) {
        Vec origin=boundary[k], edge=boundary[(k+1)%boundary.size()]-origin;
        Polygon result;
        result.reserve(points.size()+1);
        Vec prev=points.back();
        double s0=cross2(edge,prev-origin);
        for (Vec p:points) {
            double s1=cross2(edge,p-origin);
            if ((s0>=0)!=(s1>=0)) result.push_back(prev+(p-prev)*(s0/(s0-s1)));
            if (s1>=0) result.push_back(p);
            s0=s1;
            prev=p;
        }
        points.swap(result);
    }
    return points;
}
template<typename T> static std::array<double,2> project(const T& pts, Vec unit) {
    double lo=std::numeric_limits<double>::infinity(), hi=-lo;
    for (Vec v:pts) { double s=dot(v,unit); lo=std::min(lo,s); hi=std::max(hi,s); }
    return {lo,hi};
}
template<typename T> static double axis_depth(const T& a, const T& b, Vec axis) {
    double length=std::sqrt(dot(axis,axis));
    if (length<1e-11) return std::numeric_limits<double>::infinity();
    Vec unit=axis*(1/length);
    auto ar=project(a,unit), br=project(b,unit);
    return std::min(ar[1]-br[0],br[1]-ar[0]);
}
static double depth2(const Polygon& a, const Polygon& b) {
    double depth=std::numeric_limits<double>::infinity();
    for (auto p:{&a,&b}) {
        for (size_t i=0;i<p->size();i++) {
            Vec e=(*p)[(i+1)%p->size()]-(*p)[i];
            depth=std::min(depth,axis_depth(a,b,{-e.y,e.x,0}));
        }
    }
    return depth;
}
using Axes=std::array<Vec,3>;
static Axes basis(const Vertices& p) {
    Axes e{p[4]-p[0],p[2]-p[0],p[1]-p[0]};
    for (auto& v:e) v=v*(1/std::sqrt(dot(v,v)));
    return e;
}
static double depth3(const Vertices& a, const Vertices& b) {
    Axes aa=basis(a), bb=basis(b);
    double depth=std::numeric_limits<double>::infinity();
    for (Vec v:aa) depth=std::min(depth,axis_depth(a,b,v));
    for (Vec v:bb) depth=std::min(depth,axis_depth(a,b,v));
    for (Vec v:aa) for (Vec w:bb) depth=std::min(depth,axis_depth(a,b,cross(v,w)));
    return depth;
}

extern "C" void access_overlaps(int frame_count, const double* corners, double x0, double x1,
                                double y0, double y1, double* result) {
    Polygon region{{x0,y0,0},{x1,y0,0},{x1,y1,0},{x0,y1,0}};
    for (int t=0;t<frame_count;t++) result[t]=area(clip(hull(box(corners+t*24)),region));
}

// Output columns are initial-footprint intersection depth, path-dependence
// depth, and a second diagnostic depth without the present-overlap limit.
extern "C" void frame_geometry(int frame_count, int n, int blocker_id, const double* poses,
                               const double* reset_corners, double* out) {
    std::vector<Vertices> frozen(n);
    std::vector<Polygon> footprints(n);
    std::vector<double> initial_depth(n);
    for (int j=0;j<n;j++) {
        frozen[j]=box(reset_corners+j*24);
        footprints[j]=hull(frozen[j]);
    }
    for (int j=0;j<n;j++) if (j!=blocker_id) {
        initial_depth[j]=std::max(0.,depth3(frozen[blocker_id],frozen[j]));
    }
    for (int t=0;t<frame_count;t++) {
        Vertices blocker=box(poses+(t*n+blocker_id)*24);
        Polygon blocker_footprint=hull(blocker);
        double retained_depth=1., route_depth=0., diagnostic_depth=0.;
        for (int j=0;j<n;j++) {
            if (j==blocker_id) continue;
            Vertices current=box(poses+(t*n+j)*24);
            Polygon footprint=hull(current);
            retained_depth=std::min(retained_depth,depth2(footprints[j],footprint));
            if (depth2(blocker_footprint,footprints[j])<=0.001) continue;
            double frozen_depth=depth3(blocker,frozen[j]);
            if (frozen_depth<=0.001) continue;
            double current_depth=std::max(0.,depth3(blocker,current));
            double gain=frozen_depth-std::max(initial_depth[j],current_depth);
            if (gain<=0.) continue;
            auto common=clip(blocker_footprint,footprints[j]);
            auto initial_overlap=clip(common,footprints[blocker_id]);
            double newly_used_area=area(common)-area(initial_overlap)-area(clip(common,footprint))
                                  +area(clip(initial_overlap,footprint));
            if (newly_used_area<=0.000009) continue;
            diagnostic_depth=std::max(diagnostic_depth,gain);
            if (current_depth<=0.003) route_depth=std::max(route_depth,gain);
        }
        out[t*3]=retained_depth;
        out[t*3+1]=route_depth;
        out[t*3+2]=diagnostic_depth;
    }
}
