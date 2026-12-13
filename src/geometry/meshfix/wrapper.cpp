// MeshFix 原生网格修复绑定，负责拓扑构建、资源管理及 Python 导出。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <map>
#include <memory>
#include <numeric>
#include <limits>
#include <vector>
#include <string>
#include <stdexcept>
#include "include/TMesh/tmesh.h"

namespace py = pybind11;
using namespace T_MESH;
using Vertices = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Faces = py::array_t<long long, py::array::c_style | py::array::forcecast>;
// Retain the GIL: the underlying TMesh kernel has process-global state.
// 初始化一次 TMesh 全局内核。
//
// Notes:
//     调用时保留 GIL。
static void init_tmesh() {
    static const bool initialized = [] { TMesh::init(); return true; }();
    (void)initialized;
}
// 按网格顶点链表顺序收集指针。
//
// Args:
//     mesh: 原生网格。
//
// Returns:
//     借用的顶点指针数组。
static std::vector<Vertex*> vertices_of(Basic_TMesh& mesh) {
    std::vector<Vertex*> result;
    Node* n; Vertex* v;
    FOREACHVVVERTEX((&mesh.V), v, n) result.push_back(v);
    return result;
}
// 校验顶点和三角面数组并转换索引。
//
// Args:
//     vertices: (N, 3) 双精度顶点。
//     raw_faces: (M, 3) 整数面索引。
//
// Returns:
//     连续 int64 面数组。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static Faces validate_arrays(Vertices vertices, py::array raw_faces) {
    if (vertices.ndim() != 2 || raw_faces.ndim() != 2)
        throw py::value_error("Vertices and faces must be two-dimensional arrays");
    auto v = vertices.unchecked<2>();
    std::string kind = raw_faces.dtype().attr("kind").cast<std::string>();
    if (kind != "i" && kind != "u") throw py::value_error("Face indices must be integers");
    Faces faces = Faces::ensure(raw_faces);
    if (!faces) throw py::value_error("Face indices cannot be converted to int64");
    auto f = faces.unchecked<2>();
    if (v.shape(1) != 3 || f.shape(1) != 3 || v.shape(0) == 0 || f.shape(0) == 0)
        throw py::value_error("Vertices and faces must be nonempty arrays with shape (N, 3)");
    if (v.shape(0) > 1000000 || f.shape(0) > 3000000)
        throw py::value_error("Mesh exceeds supported size");
    for (py::ssize_t i = 0; i < v.shape(0); ++i)
        for (int j = 0; j < 3; ++j)
            if (!std::isfinite(v(i,j))) throw py::value_error("Vertex coordinates must be finite");
    for (py::ssize_t i = 0; i < f.shape(0); ++i) {
        for (int j = 0; j < 3; ++j)
            if (f(i,j) < 0 || f(i,j) >= v.shape(0)) throw py::value_error("Face index out of bounds");
        if (f(i,0) == f(i,1) || f(i,1) == f(i,2) || f(i,0) == f(i,2))
            throw py::value_error("A triangle requires three distinct vertex indices");
    }
    return faces;
}
// 从数组构造 TMesh 并建立可表示的流形连接。
//
// Args:
//     vertices: 顶点坐标。
//     raw_faces: 三角面索引。
//
// Returns:
//     独占原生网格所有权的智能指针。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
//     std::runtime_error: 原生操作失败时。
//
// Notes:
//     可能切开非流形边、复制顶点并调整朝向。
static std::unique_ptr<Basic_TMesh> from_arrays(Vertices vertices, py::array raw_faces) {
    auto faces = validate_arrays(vertices, raw_faces);
    init_tmesh();
    auto v = vertices.unchecked<2>();
    auto f = faces.unchecked<2>();
    auto mesh = std::make_unique<Basic_TMesh>();
    bool nonmanifold = false;
    std::vector<Vertex*> ptrs;
    ptrs.reserve(static_cast<size_t>(v.shape(0)));
    for (py::ssize_t i = 0; i < v.shape(0); ++i) {
        auto p = mesh->newVertex(v(i,0), v(i,1), v(i,2));
        mesh->V.appendTail(p); ptrs.push_back(p);
    }
    // Use an explicit edge table: adjacency is incomplete during construction,
    // so Vertex::getEdge cannot reliably find edges until all faces exist.
    std::map<std::pair<long long, long long>, Edge*> edge_table;
    auto edge = [&](long long a, long long b) {
        auto key = std::make_pair(std::min(a,b), std::max(a,b));
        auto it = edge_table.find(key);
        if (it != edge_table.end() && !(it->second->t1 && it->second->t2)) return it->second;
        auto e = mesh->newEdge(ptrs[a],ptrs[b]);
        mesh->E.appendTail(e);
        if (!ptrs[a]->e0) ptrs[a]->e0 = e;
        if (!ptrs[b]->e0) ptrs[b]->e0 = e;
        if (it != edge_table.end()) {
            // Mirror TMesh's indexed loader: cut overloaded edges and normalize
            // to a representable manifold before running topology algorithms.
            MARK_BIT(it->second, 5); MARK_BIT(e, 5); nonmanifold = true;
            it->second = e;
        } else edge_table.emplace(key,e);
        return e;
    };
    for (py::ssize_t i = 0; i < f.shape(0); ++i) {
        auto e1 = edge(f(i,0),f(i,1));
        auto e2 = edge(f(i,1),f(i,2));
        auto e3 = edge(f(i,2),f(i,0));
        auto triangle = mesh->CreateTriangle(e1, e2, e3);
        if (!triangle) triangle = mesh->CreateUnorientedTriangle(e1, e2, e3);
        if (!triangle) throw py::value_error("Cannot create a manifold triangle from the supplied faces");
    }
    mesh->removeVertices(); // TMesh topology algorithms require incident edges.
    if (nonmanifold) mesh->cutAndStitch();
    else {
        mesh->forceNormalConsistence();
        mesh->duplicateNonManifoldVertices();
    }
    mesh->deselectTriangles();
    mesh->eulerUpdate();
    if (const char* error = mesh->checkConnectivity()) throw std::runtime_error(error);
    return mesh;
}
// 导出原生网格的独立 NumPy 数组。
//
// Args:
//     mesh: 原生网格。
//
// Returns:
//     双精度顶点及 int32 零基面数组。
//
// Raises:
//     std::runtime_error: 原生操作失败时。
static py::tuple to_arrays(Basic_TMesh& mesh) {
    auto ptrs = vertices_of(mesh);
    py::array_t<double> vertices({static_cast<py::ssize_t>(ptrs.size()), py::ssize_t(3)});
    py::array_t<int> faces({static_cast<py::ssize_t>(mesh.T.numels()), py::ssize_t(3)});
    auto v = vertices.mutable_unchecked<2>(); auto f = faces.mutable_unchecked<2>();
    std::unordered_map<Vertex*, int> indices;
    indices.reserve(ptrs.size());
    for (size_t i = 0; i < ptrs.size(); ++i) {
        indices.emplace(ptrs[i], static_cast<int>(i));
        v(i,0) = ptrs[i]->x; v(i,1) = ptrs[i]->y; v(i,2) = ptrs[i]->z;
    }
    Node* n; Triangle* t; size_t i = 0;
    FOREACHVTTRIANGLE((&mesh.T), t, n) {
        if (!t || !t->e1 || !t->e2 || !t->e3) throw std::runtime_error("Invalid triangle topology");
        f(i,0) = indices.at(t->v1()); f(i,1) = indices.at(t->v2()); f(i,2) = indices.at(t->v3()); ++i;
    }
    return py::make_tuple(vertices, faces);
}
// 从本次完整网格快照提取单孔新增面和有序边界的全局索引。
//
// Args:
//     node: 当前孔的首个新增面节点，导出后前移至下一孔。
//     first_face: 本孔在完整三角面数组中的起始索引。
//     record: 本孔新增面数与三角化前边界长度。
//     faces: 与原生三角面链表顺序一致的完整快照。
//
// Returns:
//     独立 int32 face_indices 和 boundary_indices 数组，边界首尾重复。
//
// Raises:
//     std::runtime_error: 新增面标记或边界拓扑不一致。
static py::dict patch_indices(Node*& node, int first_face,
                              const Basic_TMesh::HolePatch& record,
                              const py::array_t<int>& faces) {
    auto f = faces.unchecked<2>();
    if (first_face < 0 || record.face_count <= 0 ||
        first_face > f.shape(0) || record.face_count > f.shape(0) - first_face)
        throw std::runtime_error("Invalid patch face range");
    py::array_t<int> face_indices(record.face_count);
    auto ids = face_indices.mutable_unchecked<1>();
    // 无向边键保存引用次数和有向符号；共享内边必须方向相反。
    std::map<std::pair<int, int>, std::pair<int, int>> edges;
    for (int i = 0; i < record.face_count; ++i) {
        if (!node) throw std::runtime_error("Missing patch triangle");
        auto* t = static_cast<Triangle*>(node->data);
        node = node->next();
        if (!t || !IS_VISITED(t) || !t->e1 || !t->e2 || !t->e3)
            throw std::runtime_error("Invalid patch triangle topology");
        const int row = first_face + i;
        ids(i) = row;
        for (int j = 0; j < 3; ++j) {
            const int a = f(row, j), b = f(row, (j+1)%3);
            if (a == b) throw std::runtime_error("Degenerate patch edge");
            auto& entry = edges[{std::min(a,b), std::max(a,b)}];
            ++entry.first;
            entry.second += a < b ? 1 : -1;
        }
    }
    std::map<int,int> next, incoming;
    for (const auto& [edge, info] : edges) {
        if (info.first == 2 && info.second == 0) continue;
        if (info.first != 1 || std::abs(info.second) != 1)
            throw std::runtime_error("Nonmanifold or unoriented patch edge");
        const int a = info.second > 0 ? edge.first : edge.second;
        const int b = info.second > 0 ? edge.second : edge.first;
        if (!next.emplace(a,b).second || !incoming.emplace(b,a).second)
            throw std::runtime_error("Branched patch boundary");
    }
    if (record.boundary_size < 3 || next.size() != static_cast<size_t>(record.boundary_size))
        throw std::runtime_error("Patch boundary size mismatch");
    py::array_t<int> boundary_indices(static_cast<py::ssize_t>(next.size()+1));
    auto boundary = boundary_indices.mutable_unchecked<1>();
    const int first = next.begin()->first;
    int current = first;
    for (size_t i = 0; i < next.size(); ++i) {
        auto it = next.find(current);
        if (it == next.end() || (i && current == first))
            throw std::runtime_error("Invalid patch boundary cycle");
        boundary(i) = current;
        current = it->second;
    }
    if (current != first) throw std::runtime_error("Unclosed patch boundary");
    boundary(next.size()) = first;
    py::dict patch;
    patch["face_indices"] = face_indices;
    patch["boundary_indices"] = boundary_indices;
    return patch;
}

// 使用并查集计算各顶点所属连通组件。
//
// Args:
//     mesh: 原生网格。
//     ptrs: 按顺序排列的顶点指针。
//
// Returns:
//     与 ptrs 对应的组件根索引。
static std::vector<size_t> component_ids(Basic_TMesh& mesh, const std::vector<Vertex*>& ptrs) {
    std::unordered_map<Vertex*, size_t> indices;
    indices.reserve(ptrs.size());
    std::vector<size_t> roots(ptrs.size()); std::iota(roots.begin(), roots.end(), 0);
    for (size_t i = 0; i < ptrs.size(); ++i) indices.emplace(ptrs[i], i);
    auto root = [&](size_t a) { while (roots[a] != a) { roots[a] = roots[roots[a]]; a = roots[a]; } return a; };
    Node* n; Triangle* t;
    FOREACHVTTRIANGLE((&mesh.T), t, n) {
        size_t a = root(indices.at(t->v1()));
        roots[root(indices.at(t->v2()))] = a;
        roots[root(indices.at(t->v3()))] = a;
    }
    for (size_t i = 0; i < roots.size(); ++i) roots[i] = root(i);
    return roots;
}
// Exact component-aware KD-tree. Homogeneous subtrees are skipped entirely.
// 保存边界点、所属组件、坐标及子树同质性。
struct BoundaryPoint {
    Vertex* vertex;
    size_t component;
    std::array<double, 3> xyz;
    size_t homogeneous;
};
constexpr size_t mixed = std::numeric_limits<size_t>::max();

// 原地构建组件感知 KD 树。
//
// Args:
//     points: 边界点数组。
//     lo: 子区间起点。
//     hi: 子区间末端，不含。
//     depth: 树深度。
//
// Returns:
//     同质子树的组件编号，否则 mixed。
static size_t build_tree(std::vector<BoundaryPoint>& points, size_t lo, size_t hi, int depth) {
    if (lo == hi) return mixed;
    const size_t mid = lo + (hi - lo) / 2;
    const int axis = depth % 3;
    std::nth_element(points.begin() + lo, points.begin() + mid, points.begin() + hi,
        [axis](const BoundaryPoint& a, const BoundaryPoint& b) { return a.xyz[axis] < b.xyz[axis]; });
    const size_t left = build_tree(points, lo, mid, depth + 1);
    const size_t right = build_tree(points, mid + 1, hi, depth + 1);
    auto& p = points[mid];
    p.homogeneous = (lo == mid || left == p.component) &&
                    (mid + 1 == hi || right == p.component) ? p.component : mixed;
    return p.homogeneous;
}

// 保存不同组件间最近的边界点对及距离。
struct ClosestPair {
    Vertex* a = nullptr;
    Vertex* b = nullptr;
    double distance;
};

// 搜索不同组件的最近边界点，跳过同质子树。
//
// Args:
//     points: KD 树点数组。
//     lo: 子树起点。
//     hi: 子树末端，不含。
//     depth: 深度。
//     query: 查询点。
//     best: 原地更新的最佳点对。
static void search_tree(const std::vector<BoundaryPoint>& points, size_t lo, size_t hi, int depth,
                        const BoundaryPoint& query, ClosestPair& best) {
    if (lo == hi) return;
    const size_t mid = lo + (hi - lo) / 2;
    const auto& p = points[mid];
    if (p.homogeneous == query.component) return;
    const int axis = depth % 3;
    const double delta = query.xyz[axis] - p.xyz[axis];
    if (p.component != query.component) {
        const double d = std::hypot(query.xyz[0]-p.xyz[0], query.xyz[1]-p.xyz[1], query.xyz[2]-p.xyz[2]);
        if (d <= best.distance && (!best.a || d < best.distance))
            best = {query.vertex, p.vertex, d};
    }
    if (delta < 0) {
        search_tree(points, lo, mid, depth + 1, query, best);
        if (-delta <= best.distance) search_tree(points, mid + 1, hi, depth + 1, query, best);
    } else {
        search_tree(points, mid + 1, hi, depth + 1, query, best);
        if (delta <= best.distance) search_tree(points, lo, mid, depth + 1, query, best);
    }
}

// 查找距离阈值内跨组件最近边界点对。
//
// Args:
//     mesh: 原生网格。
//     threshold: 最大欧氏距离。
//
// Returns:
//     最近点对，找不到时指针为空。
static ClosestPair closest(Basic_TMesh& mesh, double threshold) {
    ClosestPair best{nullptr, nullptr, threshold};
    if (mesh.T.numels() == 0 || mesh.shells() < 2) return best;
    auto ptrs = vertices_of(mesh);
    auto components = component_ids(mesh, ptrs);
    std::vector<BoundaryPoint> points;
    for (size_t i = 0; i < ptrs.size(); ++i) {
        auto* v = ptrs[i];
        if (v->e0 && v->isOnBoundary())
            points.push_back({v, components[i], {double(v->x), double(v->y), double(v->z)}, mixed});
    }
    if (points.empty() || build_tree(points, 0, points.size(), 0) != mixed) return best;
    for (const auto& p : points) {
        search_tree(points, 0, points.size(), 0, p, best);
        if (best.a && best.distance == 0) break;
    }
    return best;
}

// 检查连接距离阈值。
//
// Args:
//     threshold: 有限非负距离。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static void validate_threshold(double threshold) {
    if (!std::isfinite(threshold) || threshold < 0)
        throw py::value_error("Join distance must be finite and nonnegative");
}

// 循环连接距离阈值内的不同组件。
//
// Args:
//     mesh: 原地修改的原生网格。
//     threshold: 最大连接距离。
//
// Returns:
//     成功连接次数。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static int join_components(Basic_TMesh& mesh, double threshold) {
    validate_threshold(threshold);
    if (!mesh.T.numels()) return 0;
    int joined = 0;
    int remaining = mesh.shells();
    while (remaining > 1) {
        const auto pair = closest(mesh, threshold);
        if (!pair.a || !mesh.joinBoundaryLoops(pair.a, pair.b, true, false)) break;
        mesh.eulerUpdate();
        ++joined;
        const int now = mesh.shells();
        if (now >= remaining) break; // Native join must make progress.
        remaining = now;
    }
    return joined;
}

// 填补满足边界边数限制的孔洞。
//
// Args:
//     mesh: 原地修改的网格。
//     max_edges: 非负边数上限，0 表示不限制。
//     result: 非空时输出逐孔补洞结果字典；未尝试任何孔时返回成功及空字典。
//
// Returns:
//     三角面数量增加时为 true。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static bool fill(Basic_TMesh& mesh, int max_edges, py::dict* result = nullptr) {
    if (max_edges < 0) throw py::value_error("max_edges must be nonnegative");
    std::vector<Basic_TMesh::HolePatch> records;
    const int before = mesh.T.numels();
    if (before && mesh.boundaries()) {
        mesh.deselectTriangles(); // Never inherit native selection from another operation.
        try {
            mesh.fillSmallBoundaries(max_edges, false, result ? &records : nullptr);
            if (result) {
                // 先验证原生计数，再访问链表节点，避免异常计数导致越界。
                const int added = mesh.T.numels() - before;
                int expected = 0;
                for (const auto& record : records) {
                    if (record.face_count < 0 || record.face_count > added - expected)
                        throw std::runtime_error("Invalid patch triangle count");
                    expected += record.face_count;
                }
                if (expected != added)
                    throw std::runtime_error("Patch triangle count mismatch");
                // 导出一次完整快照，新增面与该快照共享同一索引空间。
                const auto snapshot = to_arrays(mesh);
                (*result)["vertices"] = snapshot[0];
                (*result)["faces"] = snapshot[1];
                const auto faces = snapshot[1].cast<py::array_t<int>>();
                // 原生新增面插入链表头，按尝试顺序逆向提取各孔索引。
                Node* node = mesh.T.head();
                int first_face = 0;
                std::vector<py::dict> patches;
                patches.reserve(records.size());
                for (auto it = records.rbegin(); it != records.rend(); ++it) {
                    if (it->face_count == 0) continue;
                    patches.push_back(patch_indices(node, first_face, *it, faces));
                    first_face += it->face_count;
                }
                py::dict by_hole;
                for (size_t i = 0; i < patches.size(); ++i)
                    by_hole[py::int_(i)] = patches[patches.size() - 1 - i];
                (*result)["is_success"] = py::bool_(patches.size() == records.size());
                (*result)["num_holes"] = py::int_(patches.size());
                (*result)["patches"] = by_hole;
            }
        } catch (...) {
            mesh.deselectTriangles();
            mesh.eulerUpdate();
            throw;
        }
        mesh.deselectTriangles();
        mesh.eulerUpdate();
    } else if (result) {
        const auto snapshot = to_arrays(mesh);
        (*result)["vertices"] = snapshot[0];
        (*result)["faces"] = snapshot[1];
        (*result)["is_success"] = py::bool_(true);
        (*result)["num_holes"] = py::int_(0);
        (*result)["patches"] = py::dict();
    }
    return mesh.T.numels() > before;
}

// 校验并复制输入数组，不建立原生拓扑。
//
// Args:
//     vertices: 顶点坐标。
//     raw_faces: 三角面索引。
//
// Returns:
//     独立顶点和 int32 面数组。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static py::tuple copy_arrays(Vertices vertices, py::array raw_faces) {
    auto faces = validate_arrays(vertices, raw_faces);
    return py::make_tuple(vertices.attr("copy")(), faces.attr("astype")("int32"));
}

// One owner per mesh. No global IDs, manual release or duplicate file APIs.
// 管理单个网格及其原生修复资源。
//
// Notes:
//     构造时复制输入，首次算法操作才建立 TMesh；不暴露文件读写接口。
class MeshFix {
    py::tuple input_;
    std::unique_ptr<Basic_TMesh> mesh_;

    // 惰性构造并返回原生网格。
    //
    // Returns:
    //     由本对象拥有的网格引用。
    //
    // Raises:
    //     py::value_error: 输入形状、索引或参数无效时。
    //     std::runtime_error: 原生操作失败时。
    Basic_TMesh& native() {
        if (!mesh_) {
            mesh_ = from_arrays(input_[0].cast<Vertices>(), input_[1].cast<py::array>());
            input_ = py::tuple();
        }
        return *mesh_;
    }

public:
    // 复制并校验输入网格。
    //
    // Args:
    //     vertices: 非空 (N, 3) 有限顶点坐标。
    //     faces: 非空 (M, 3) 零基整数三角面。
    //
    // Raises:
    //     py::value_error: 输入形状、索引或参数无效时。
    MeshFix(Vertices vertices, py::array faces) : input_(copy_arrays(vertices, faces)) {}

    // 导出当前网格的独立数组。
    //
    // Returns:
    //     顶点和三角面数组。
    //
    // Raises:
    //     std::runtime_error: 原生操作失败时。
    py::tuple arrays() {
        if (mesh_) return to_arrays(*mesh_);
        return py::make_tuple(input_[0].attr("copy")(), input_[1].attr("copy")());
    }

    // 填补满足边界边数限制的孔洞。
    //
    // Args:
    //     max_edges: 非负边数上限，0 不限制。
    //     return_patch: 是否返回完整网格快照及本次新增面与边界索引。
    //
    // Returns:
    //     默认返回是否新增三角面；开启时返回逐孔补洞结果字典。
    //     不保证全部孔洞已填补。
    //
    // Raises:
    //     py::value_error: 输入形状、索引或参数无效时。
    py::object fill_holes(int max_edges, bool return_patch) {
        if (max_edges < 0) throw py::value_error("max_edges must be nonnegative");
        auto& mesh = native();
        if (!return_patch) return py::bool_(fill(mesh, max_edges));
        py::dict result;
        fill(mesh, max_edges, &result);
        return result;
    }

    // 删除小连通组件。
    //
    // Args:
    //     min_area: 非负有限面积阈值；None 只保留面数最大的组件。
    //
    // Returns:
    //     删除的组件数量。
    //
    // Raises:
    //     py::value_error: 输入形状、索引或参数无效时。
    int remove_small_components(py::object min_area) {
        if (!min_area.is_none()) {
            const double area = min_area.cast<double>();
            if (!std::isfinite(area) || area < 0)
                throw py::value_error("min_area must be finite and nonnegative");
            if (area == 0) return 0;
            auto& mesh = native();
            return mesh.T.numels() ? mesh.removeSmallestComponents(area) : 0;
        }
        auto& mesh = native();
        return mesh.T.numels() ? mesh.removeSmallestComponents() : 0;
    }

    // 连接阈值内的不同组件边界。
    //
    // Args:
    //     max_distance: 非负有限距离阈值。
    //
    // Returns:
    //     成功连接次数。
    //
    // Raises:
    //     py::value_error: 输入形状、索引或参数无效时。
    int join(double max_distance) {
        validate_threshold(max_distance);
        return join_components(native(), max_distance);
    }

    // 执行原生退化面和自相交清理。
    //
    // Returns:
    //     原生清理成功时为 true。
    bool clean() {
        auto& mesh = native();
        return !mesh.T.numels() || mesh.meshclean();
    }

    // 按选项依次执行连接、删除组件、补洞和清理。
    //
    // Args:
    //     remove: 是否删除小组件。
    //     holes: 是否补洞。
    //     cleanup: 是否清理退化面和自相交。
    //     connect: 是否连接组件。
    //     threshold: 最大连接距离。
    //     return_patch: 是否返回最终网格快照及逐孔索引；仅允许补洞为最后一步。
    //
    // Returns:
    //     默认 None；开启时返回与 fill_holes(return_patch=True) 相同的字典。
    //
    // Raises:
    //     py::value_error: 参数无效或请求无法保证有效的补洞索引。
    //     std::runtime_error: 原生操作失败时。
    //
    // Notes:
    //     清理可能删除、重建三角面并再次补洞，不能复用清理前的索引。
    //     所有参数在任何拓扑修改之前验证。
    py::object repair(bool remove, bool holes, bool cleanup, bool connect, double threshold,
                      bool return_patch) {
        validate_threshold(threshold);
        if (return_patch && (!holes || cleanup))
            throw py::value_error("return_patch requires fill_holes=True and clean=False; cleaning can invalidate patch indices");
        if (!remove && !holes && !cleanup && !connect) return py::none();
        if (connect) join(threshold);
        if (remove) remove_small_components(py::none());
        if (return_patch) return fill_holes(0, true);
        if (holes) fill(native(), 0);
        if (cleanup && !clean())
            throw std::runtime_error("Mesh cleaning could not resolve all intersections/degeneracies");
        return py::none();
    }
};

PYBIND11_MODULE(meshfix, m) {
    m.doc()="MeshFix 原生网格修复模块。";
    py::register_local_exception_translator([](std::exception_ptr p) {
        try { if (p) std::rethrow_exception(p); }
        catch (const char* message) { PyErr_SetString(PyExc_RuntimeError, message); }
    });
    py::class_<MeshFix>(m, "MeshFix", R"doc(管理单个网格及其原生修复资源。

Notes:
    构造时复制输入，首次算法操作才建立 TMesh；不暴露文件读写接口。)doc")
        .def(py::init<Vertices, py::array>(), py::arg("vertices"), py::arg("faces"), R"doc(复制并校验输入网格。

Args:
    vertices: 非空 (N, 3) 有限顶点坐标。
    faces: 非空 (M, 3) 零基整数三角面。

Raises:
    ValueError: 输入形状、索引或参数无效时。)doc")
        .def("to_numpy", &MeshFix::arrays, R"doc(导出当前网格的独立数组。

Returns:
    顶点和三角面数组。

Raises:
    RuntimeError: 原生操作失败时。)doc")
        .def("fill_holes", &MeshFix::fill_holes, py::arg("max_edges")=0,
             py::kw_only(), py::arg("return_patch")=false,
             R"doc(填补满足边界边数限制的孔洞，原地更新网格。

Args:
    max_edges: 非负边数上限，0 不限制。
    return_patch: True 时返回完整网格快照及逐孔索引。

Returns:
    默认返回 bool，表示是否新增三角面。
    return_patch=True 时返回字典：
        vertices: 补洞后的完整 float64 顶点数组。
        faces: 补洞后的完整 int32 三角面数组。
        is_success: 本次符合条件且尝试的孔是否均成功。
        num_holes: 成功补洞数量。
        patches: 按本次成功顺序从 0 编号，每孔包含：
            face_indices: int32 一维数组，新增面在 faces 中的行索引。
            boundary_indices: int32 一维数组，闭合边界在 vertices 中的索引，
                首尾重复，沿新增面朝向排列，从最小全局索引开始。
    无符合条件的孔时 is_success=True，num_holes=0，patches={}。
    部分失败保留成功孔；不保证整个网格封闭。

Notes:
    索引仅对应同一返回字典的快照，不对应输入或后续修改的网格。
    快照独立于原生对象；不复制每孔几何，不使用坐标匹配。
    因 max_edges 跳过的孔不计为失败。

Raises:
    ValueError: 输入形状、索引或参数无效时。)doc")
        .def("remove_small_components", &MeshFix::remove_small_components, py::arg("min_area")=py::none(),
             R"doc(删除小连通组件。

Args:
    min_area: 非负有限面积阈值；None 只保留面数最大的组件。

Returns:
    删除的组件数量。

Raises:
    ValueError: 输入形状、索引或参数无效时。)doc")
        .def("join_components", &MeshFix::join, py::arg("max_distance")=0.5,
             R"doc(连接阈值内的不同组件边界。

Args:
    max_distance: 非负有限距离阈值。

Returns:
    成功连接次数。

Raises:
    ValueError: 输入形状、索引或参数无效时。)doc")
        .def("clean", &MeshFix::clean, R"doc(执行原生退化面和自相交清理。

Returns:
    原生清理成功时为 true。)doc")
        .def("repair", &MeshFix::repair, py::kw_only(), py::arg("remove_small")=true,
             py::arg("fill_holes")=true, py::arg("clean")=true, py::arg("join_components")=false,
             py::arg("join_distance_threshold")=0.5, py::arg("return_patch")=false,
             R"doc(按选项依次执行连接、删除组件、补洞和清理。

Args:
    remove_small: 是否删除小组件。
    fill_holes: 是否补洞。
    clean: 是否清理。
    join_components: 是否连接组件。
    join_distance_threshold: 最大连接距离。
    return_patch: 仅 fill_holes=True 且 clean=False 时允许；返回最终网格及逐孔索引。

Returns:
    默认 None；return_patch=True 时返回与 fill_holes(return_patch=True) 一致的字典。

Raises:
    ValueError: 输入、参数无效或 return_patch 与所选修复步骤冲突（修改网格前拒绝）。
    RuntimeError: 原生操作失败时。

Notes:
    clean 可能删除、重建面并再次补洞，即使 fill_holes=False 也可能改变开放边界。
    完整清理流程不提供补洞索引；不得把清理前的索引用于最终网格。
    所选操作全部关闭时不构造原生网格。)doc");
}
