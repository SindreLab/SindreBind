# sindre_bind

Python 与 C++ 混合工具库，提供网格修复、图割优化、CPU 几何算法和经过认证的加密。

支持 Windows / Linux 64 位；CI 构建和测试 CPython 3.12、3.13、3.14 的 x64 安装包。
不提供自由线程 Python、32 位或 macOS 安装包。

## 目录结构

详见 [目录结构](docs/目录结构.md) 与 [2.0 迁移指南](docs/2.0版本迁移.md)。

## 开发原则

C++20、Clang 优先开发、稳定与不崩溃优先；算法正确性和原生进程安全是验收门槛。正式发布按平台固定工具链。全库自行维护且支持注释的文件必须有中文文件头；所有具名函数和类（含私有及内部实现）必须有 Google 风格中文文档，Python 原生导出也必须提供中文运行时 docstring。详见 [项目开发原则](docs/开发原则.md) 和 [注释规范](docs/中文注释规范.md)。

## 安装

```bash
pip install sindre_bind
```

从源码安装需要支持 C++20 的编译器（建议 Windows Visual Studio 2022 C++ Build Tools、Linux GCC 11+ 或 Clang 14+）。预编译 Linux wheel 使用 manylinux_2_28 构建环境；C++20 源码标准不代表自动满足旧系统的运行时 ABI，兼容性以 wheel 检查为准。
CMake、pybind11 和构建工具通过 PEP 517 自动安装：

```bash
pip install .
pip install '.[test]'
python -m pytest tests -q
```

安装包从源码构建，只携带当前 Python ABI 和平台的原生模块；不再携带预编译的跨平台二进制文件。
模块独立按需导入：

```python
from sindre_bind import crypto, optimization
from sindre_bind.geometry import meshfix, voxelize
from sindre_bind.optimization import gco
```

## 快速示例

完整的可运行示例位于 [`examples/`](examples/)，覆盖加密、图割、网格修复和 CPU 几何处理。
安装库后从仓库根目录运行：

```bash
python examples/quickstart.py
```

示例默认把生成的文件写入 `example_output/`，也可以用 `--output` 指定输出目录。

## 网格修复

```python
import numpy as np
from sindre_bind.geometry.meshfix import MeshFix

vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float)
faces = np.array([[0,2,1], [0,1,3], [1,2,3]], dtype=np.int64)

mesh = MeshFix(vertices, faces)
mesh.fill_holes()                        # 仅补洞
v, f = mesh.to_numpy()
```

- `fill_holes(max_edges=0, *, return_patch=False)`：填补边界孔洞；0 表示不限制边界边数。默认返回是否新增了面；`return_patch=True` 返回逐孔结果字典。

```python
mesh = MeshFix(vertices, faces)
result = mesh.fill_holes(return_patch=True)
v, f = result["vertices"], result["faces"]
for hole_id, patch in result["patches"].items():
    patch_faces = f[patch["face_indices"]]  # 完整网格中的三角面
    boundary = v[patch["boundary_indices"]]  # 有序闭合边界线
```

结果包含完整网格快照 `vertices`（float64）、`faces`（int32）以及 `is_success`、`num_holes`、`patches`。每孔仅包含一维 int32 `face_indices`（新增面行索引）和 `boundary_indices`（有序边界顶点索引，首尾重复，沿新增面朝向，从最小全局索引开始）。索引仅对应本次完整网格快照，不对应输入或后续网格。快照独立于原生对象。无符合条件的孔时 is_success=True、num_holes=0、patches={}；部分失败保留成功孔。超过边数限制而跳过的孔不计为失败。

- `remove_small_components(min_area=None)`：按面积阈值删除组件；默认只保留面数最大的组件。
- `join_components(max_distance=0.5)`：仅连接不同组件的边界；采用精确的组件感知 KD-tree 搜索。
- `clean()`：运行原生退化面和自相交清理，返回是否达到原生清理目标。
- `repair()`：按显式参数组合操作；默认删除其他组件、补洞、清理。可通过关键字关闭任一步；清理失败抛异常。
- `mesh_fix(vertices, faces, ...)`：保留原一键修复入口，内部委托给同一个类。
- `repair(clean=False, return_patch=True)` 或 `mesh_fix(vertices, faces, clean=False, return_patch=True)`：在连接、删除组件后最后执行补洞，返回最终网格及逐孔索引。必须启用 `fill_holes`，并关闭 `clean`；不符合时在修改网格前抛出 `ValueError`。完整清理可能删面、重建及再次补洞（即使显式关闭补洞），不返回可能失效的补片索引。单独补洞后继续修改对象时，旧索引仍只属于旧快照。
- 构造与未执行操作的 `to_numpy()` 不改变输入拓扑；首次原生操作会建立 TMesh 所需的流形连接与一致朝向，可能复制非流形顶点、删除孤立点或调整面朝向。
- 数组必须非空且形状为 (N, 3)/(M, 3)，坐标有限，面索引为有效整数且三角形索引互异。输入和导出数组彼此独立。
- Python 不再管理网格 ID，也不再暴露文件读写和通用法向翻转接口。文件读写由调用方负责。
- 原生操作保留 GIL：TMesh 使用进程全局状态，不能在同一进程内并行调用。

## 图割优化

```python
import numpy as np
from sindre_bind.optimization import gco

edges = np.array([[0,1], [1,2], [2,3]])
weights = np.array([3,10,1])
unary = np.array([[2,8], [7,3], [8,2], [6,4]])
smooth = np.array([[0,1], [1,0]])
labels = gco.cut_general_graph(edges, weights, unary, smooth)
```

整数代价保留原值。浮点代价按一致的定点精度转换：一元代价 `1e5`，边权 `1e3`，
标签平滑代价 `1e2`；边权与平滑代价的乘积与一元代价处于同一尺度。
超出原生安全范围会报错，不会静默归零或溢出。可显式传 `down_weight_factor`，
同时缩小一元代价和边权；默认不自动归一化。

边须满足 `0 <= 起点 < 终点 < 节点数`，权重非负；空边数组合法。
平滑矩阵须对称、非负、对角为零。`expansion` 还要求适合 alpha-expansion 的代价条件；
非度量代价可以选择 `swap`。算法失败会抛异常，不会自动更换算法。

### 统一优化接口

```python
from sindre_bind.optimization import GraphCut

result = GraphCut(unary, edges, weights, smooth).solve(method="gco")
print(result.labels, result.energy, result.elapsed_time)
```

2.0 起唯一入口为 `sindre_bind.optimization.gco`，旧顶层导入路径已移除。
统一成对优化接口支持 GCO、TRW-S、QPBO、LSA-TR 与 SRMP；其他求解器不接受未实现的方法名，也不会自动回退。
TRW-S 支持非度量和非对称成对代价，直接使用浮点代价并返回能量下界：

```python
result = GraphCut(unary, edges, weights, smooth).solve(method='trws', n_iter=100)
print(result.labels, result.energy, result.lower_bound)
```

QPBO 未确定标签为 -1，部分解的 energy 为 None；LSA-TR 支持完整二值近似解与初始标签。

结果能量按原始输入计算；未提供的下界、迭代次数和收敛状态为 `None`。
详见 [优化算法架构与候选](docs/优化算法.md)。

## 加密

```python
from sindre_bind import crypto

crypt = crypto.Crypto('your-explicit-password')
encrypted = crypt.encrypt_memory(b'hello')
assert crypt.decrypt_memory(encrypted) == b'hello'
crypt.encrypt_file('model.onnx', 'model.enc')
crypt.decrypt_file('model.enc', 'model-restored.onnx')
```

使用 `cryptography` 的 AES-256-GCM，Scrypt 派生密钥，每条消息使用随机盐和 nonce。
错误密钥、篡改及截断数据抛 `ValueError`。文件按块处理，认证成功后才原子替换目标；
操作失败保留已有目标文件。输入输出为同一文件（包括硬链接）时拒绝处理。
`is_encrypted_file()` 只检查格式与最小长度，真实性由解密时校验。

**1.1.0 格式不兼容旧 XOR 密文。** 密钥必须显式提供，空密钥不再使用固定默认值。
升级前先用旧版本将自己已有的数据恢复为明文，再使用新版本加密；保留原始备份。
内存和文件接口使用同一新格式，可以相互解密。

## CI/CD

- 推送 `main`、Pull Request、手动运行：构建 Windows 和 manylinux 的 CPython 3.12–3.14 wheels，安装后运行回归测试。
- Linux 开发与质量检查使用 Clang 18（Release、ASan/UBSan、clang-tidy），正式 wheel 使用 GCC；Windows 正式 wheel 使用 MSVC，并增加 clang-cl 编译验证。
- Linux wheel 固定 manylinux_2_28，并在 Ubuntu 22.04 实际安装测试；发布须通过该检查。
- 源码包单独重新安装、测试，防止发布的 sdist 缺少源码。
- 推送与版本一致的 `v*` 标签：构建测试通过后创建 GitHub Release，附带 wheels 和 sdist。
- PyPI 发布默认关闭。配置 Trusted Publisher、`pypi` 环境及仓库变量 `PYPI_PUBLISH_ENABLED=true` 后启用。

详见 [开发与发布](docs/开发与发布.md) 、[升级说明](docs/1.1版本迁移.md) 和 [MeshFix 迁移](docs/MeshFix迁移.md)。

第三方源码沿用各自文件中的许可声明，见 `src/geometry/meshfix` 与 `src/optimization/gco/src/GCO_README.TXT`。

## MMGS surface remeshing

```python
from sindre_bind.geometry import mmgs
vertices, faces = mmgs.remesh(vertices, faces, hmin=0.05, hmax=0.5, hausd=0.02,
                              feature_angle=30, anisotropic=True)
```

Optional fixed_vertices, feature_edges, required_edges and scalar/tensor metric. Only MMGS is built, no additional Python runtime dependencies. See [build and upstream notes](src/geometry/mmgs/UPSTREAM.md).

## CPU 几何与属性处理（学习研究）

- `pymcubes`：SDF、TSDF、占据场、离散标签的等值面提取，可选高斯及约束平滑（`pip install '.[smoothing]'`）。
- `mesh_inpaint`：连续顶点/面属性、离散标签、概率及 UV 顶点采样补全。
- `rasterizer`：CPU 光栅化、深度/法线/属性图、二维特征反投影、多视图融合、UV 烘焙与批处理。

三者不依赖 CUDA、PyTorch 或 OpenGL；平滑外的基础功能不需要 SciPy。源码及研究使用限制见 [CPU 几何模块](docs/CPU几何算法.md)。

```python
import numpy as np
from sindre_bind.geometry import pymcubes
x,y,z = np.ogrid[-1:1:64j,-1:1:64j,-1:1:64j]
vertices, faces = pymcubes.sdf_to_mesh(x*x+y*y+z*z-0.64,
    spacing=(2/63,)*3, origin=(-1.,)*3)
```

## CPU 表面体素化

`voxelize` 使用上游 Triangle-Box Overlap / SAT 算法标记与三角网格表面相交的体素。该模块是纯 CPU C++20 实现，不依赖 CUDA、Torch、Boost 或 OpenMP。

```python
import numpy as np
from sindre_bind.geometry import voxelize

vertices = np.array([[0.1, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
faces = np.array([[0, 1, 2]], dtype=np.int64)
indices = voxelize.voxelize_surface(
    vertices, faces, origin=(0, 0, 0), voxel_size=1.0, shape=(2, 2, 2)
)
```

默认返回排序去重的稀疏体素索引；`return_dense=True` 同时返回三维 bool 占用网格。此接口只做表面体素化，不填充内部、不修复自相交，也不推断水密性。算法来源、MIT 许可和资源限制见 [体素化说明](docs/表面体素化.md) 与 `src/geometry/voxelize/UPSTREAM.md`。
