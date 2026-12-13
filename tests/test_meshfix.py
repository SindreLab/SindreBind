"""MeshFix 接口、职责分离与原生安全回归。"""
import gc

import numpy as np
import pytest
from sindre_bind.geometry import meshfix


@pytest.fixture
def tetra():
    """创建四面体网格。
    
    Returns:
        顶点和三角面数组。
    """
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=int)
    return v, f


def test_constructor_and_export_preserve_input(tetra):
    """验证构造与导出保留输入。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    v = np.vstack([v, [8., 9., 10.]])
    f = f[::-1].copy()
    f[0] = f[0, ::-1]
    mesh = meshfix.MeshFix(v, f)
    a, b = mesh.to_numpy()
    np.testing.assert_array_equal(a, v)
    np.testing.assert_array_equal(b, f)
    a[:] = 0
    b[:] = 0
    np.testing.assert_array_equal(mesh.to_numpy()[0], v)
    np.testing.assert_array_equal(mesh.to_numpy()[1], f)
    v[:] = 0
    assert np.any(mesh.to_numpy()[0])


def test_small_mesh_hole_is_filled(tetra):
    """验证按边数限制补洞。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    mesh = meshfix.MeshFix(v, f[:-1])
    assert not mesh.fill_holes(max_edges=2)
    assert mesh.fill_holes(max_edges=3)
    assert len(mesh.to_numpy()[1]) == 4
    assert not mesh.fill_holes()
    assert len(f) == 4


def validate_patch_snapshot(mesh, result, added):
    """验证快照、全局索引、闭环以及新增面分组。

    Args:
        mesh: 原生网格。
        result: 补洞字典。
        added: 本次新增三角面数。
    """
    v, f = result["vertices"], result["faces"]
    np.testing.assert_array_equal(v, mesh.to_numpy()[0])
    np.testing.assert_array_equal(f, mesh.to_numpy()[1])
    assert v.dtype == np.float64 and f.dtype == np.int32
    assert result["num_holes"] == len(result["patches"])
    assert list(result["patches"]) == list(range(result["num_holes"]))
    all_ids = []
    for patch in result["patches"].values():
        assert set(patch) == {"face_indices", "boundary_indices"}
        ids, rim = patch["face_indices"], patch["boundary_indices"]
        assert ids.dtype == rim.dtype == np.int32
        assert ids.ndim == rim.ndim == 1 and len(ids) and len(rim) >= 4
        assert ids.min() >= 0 and ids.max() < len(f)
        assert rim.min() >= 0 and rim.max() < len(v)
        assert rim[0] == rim[-1] == rim[:-1].min()
        assert len(np.unique(rim[:-1])) == len(rim)-1
        edges = {}
        for face in f[ids]:
            for i in range(3):
                a, b = face[i], face[(i+1)%3]
                key = tuple(sorted((a,b)))
                edges.setdefault(key, []).append((a,b))
        assert set(zip(rim[:-1],rim[1:])) == {directions[0] for directions in edges.values()
                                            if len(directions) == 1}
        all_ids.extend(ids.tolist())
    assert sorted(all_ids) == list(range(added))


@pytest.mark.parametrize("max_edges, expected_faces", [(2, 0), (3, 1), (0, 1)])
def test_fill_holes_return_patch(tetra, max_edges, expected_faces):
    """验证首次规范化后的全局索引、坐标与数组独立性。

    Args:
        tetra: 四面体测试网格。
        max_edges: 补洞边数限制。
        expected_faces: 预期新增面数。
    """
    v, f = tetra
    mesh = meshfix.MeshFix(np.vstack([v, [8., 9., 10.]]), f[:-1, ::-1])
    result = mesh.fill_holes(max_edges, return_patch=True)
    assert result["is_success"] is True
    assert result["num_holes"] == expected_faces
    assert len(result["faces"]) == 3 + expected_faces
    validate_patch_snapshot(mesh, result, expected_faces)
    if expected_faces:
        patch = result["patches"][0]
        assert {tuple(p) for p in result["vertices"][patch["boundary_indices"][:-1]]} == {
            tuple(p) for p in v[f[-1]]}
        assert {tuple(p) for p in result["vertices"][result["faces"][patch["face_indices"]]].reshape(-1,3)} == {
            tuple(p) for p in v[f[-1]]}
        snapshot_v, snapshot_f = mesh.to_numpy()
        result["vertices"][:] = -100
        result["faces"][:] = -1
        patch["face_indices"][:] = -1
        patch["boundary_indices"][:] = -1
        np.testing.assert_array_equal(mesh.to_numpy()[0], snapshot_v)
        np.testing.assert_array_equal(mesh.to_numpy()[1], snapshot_f)
    empty = mesh.fill_holes(max_edges, return_patch=True)
    assert empty["is_success"] and empty["num_holes"] == 0
    validate_patch_snapshot(mesh, empty, 0)
    assert mesh.fill_holes(max_edges) is False


def test_fill_holes_patch_multiple_boundaries(tetra):
    """验证多孔独立索引及后续调用不改变先前快照。

    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    pyramid = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[.5,.5,1.]]) + 5
    sides = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    mesh = meshfix.MeshFix(np.vstack([v, pyramid]), np.vstack([f[:-1], sides+4]))
    first = mesh.fill_holes(3, return_patch=True)
    assert first["is_success"] and first["num_holes"] == 1
    validate_patch_snapshot(mesh, first, 1)
    first_faces = first["faces"].copy()
    second = mesh.fill_holes(4, return_patch=True)
    assert second["is_success"] and second["num_holes"] == 1
    validate_patch_snapshot(mesh, second, 2)
    np.testing.assert_array_equal(first["faces"], first_faces)
    assert len(second["faces"]) == 10
    mesh = meshfix.MeshFix(np.vstack([v, pyramid]), np.vstack([f[:-1], sides+4]))
    result = mesh.fill_holes(return_patch=True)
    assert result["is_success"] and result["num_holes"] == 2
    validate_patch_snapshot(mesh, result, 3)
    for patch in result["patches"].values():
        expected = v[f[-1]] if len(patch["face_indices"]) == 1 else pyramid[:4]
        assert {tuple(p) for p in result["vertices"][patch["boundary_indices"][:-1]]} == {
            tuple(p) for p in expected}
    assert sorted(len(p["face_indices"]) for p in result["patches"].values()) == [1,2]


def test_fill_holes_patch_partial_failure(tetra):
    """验证孤立三角面失败时保留其他成功孔索引。

    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    mesh = meshfix.MeshFix(np.vstack([v, v[:3]+5]), np.vstack([f[:-1], [[4, 5, 6]]]))
    result = mesh.fill_holes(return_patch=True)
    assert result["is_success"] is False and result["num_holes"] == 1
    validate_patch_snapshot(mesh, result, 1)
    assert len(result["faces"]) == 5
    empty = mesh.fill_holes(return_patch=True)
    assert empty["is_success"] is False and empty["num_holes"] == 0
    validate_patch_snapshot(mesh, empty, 0)
    assert mesh.fill_holes() is False


def test_fill_holes_patch_empty_and_invalid(tetra):
    """验证封闭、无面及非法参数的快照行为。

    Args:
        tetra: 四面体测试网格。
    """
    mesh = meshfix.MeshFix(*tetra)
    with pytest.raises(ValueError):
        mesh.fill_holes(-1, return_patch=True)
    np.testing.assert_array_equal(mesh.to_numpy()[1], tetra[1])
    for _ in range(2):
        result = mesh.fill_holes(return_patch=True)
        assert result["is_success"] and result["num_holes"] == 0
        validate_patch_snapshot(mesh, result, 0)
        assert mesh.fill_holes() is False
        mesh.remove_small_components(min_area=100)


def test_repair_patch_requires_final_fill(tetra):
    """拒绝会使逐孔索引失效的参数组合，且不修改对象。

    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    # 使用孤立点确认在校验失败前没有首次原生拓扑规范化。
    vertices = np.vstack([v, [8., 9., 10.]])
    faces = f[:-1].copy()
    mesh = meshfix.MeshFix(vertices, faces)
    for options in ({"clean": True}, {"clean": False, "fill_holes": False}):
        with pytest.raises(ValueError, match="return_patch requires"):
            mesh.repair(return_patch=True, **options)
        with pytest.raises(ValueError, match="return_patch requires"):
            meshfix.mesh_fix(vertices, faces, return_patch=True, **options)
        np.testing.assert_array_equal(mesh.to_numpy()[0], vertices)
        np.testing.assert_array_equal(mesh.to_numpy()[1], faces)


def test_repair_patch_after_component_removal(tetra):
    """验证先删除小组件、最后补洞时索引属于最终网格。

    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    vertices = np.vstack([v, v[:3] * .1 + 5])
    faces = np.vstack([f[:-1], [[4, 5, 6]]])
    mesh = meshfix.MeshFix(vertices, faces)
    result = mesh.repair(clean=False, return_patch=True)
    assert result["is_success"] and result["num_holes"] == 1
    assert len(result["vertices"]) == len(result["faces"]) == 4
    validate_patch_snapshot(mesh, result, 1)
    other = meshfix.mesh_fix(vertices, faces, clean=False, return_patch=True)
    assert other["is_success"] and other["num_holes"] == 1
    np.testing.assert_array_equal(other["vertices"], result["vertices"])
    np.testing.assert_array_equal(other["faces"], result["faces"])
    for key in ("face_indices", "boundary_indices"):
        np.testing.assert_array_equal(other["patches"][0][key], result["patches"][0][key])


def test_patch_snapshot_after_topology_change(tetra):
    """验证后续删除组件改变索引，但旧结果快照保持自洽。

    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    mesh = meshfix.MeshFix(np.vstack([v, v * .1 + 5]), np.vstack([f[:-1], f[:-1]+4]))
    result = mesh.fill_holes(return_patch=True)
    assert result["num_holes"] == 2
    validate_patch_snapshot(mesh, result, 2)
    saved_faces = result["faces"].copy()
    saved_vertices = result["vertices"].copy()
    mesh.remove_small_components()
    assert len(mesh.to_numpy()[1]) == 4
    assert len(result["faces"]) == 8
    np.testing.assert_array_equal(result["faces"], saved_faces)
    np.testing.assert_array_equal(result["vertices"], saved_vertices)
    assert mesh.repair() is None


def test_default_small_mesh_repair(tetra):
    """验证默认修复。
    
    Args:
        tetra: 四面体测试网格。
    """
    fixed = meshfix.mesh_fix(*tetra)
    assert len(fixed[1]) == 4


def two_disks():
    """创建两个开放圆盘组件。
    
    Returns:
        顶点和三角面数组。
    """
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,0],
                  [1.2,0,0],[2.2,0,0],[2.2,1,0],[1.2,1,0],[1.7,.5,0]])
    f = np.array([[4,0,1],[4,1,2],[4,2,3],[4,3,0],
                  [9,5,6],[9,6,7],[9,7,8],[9,8,5]])
    return v, f


def test_component_join_threshold_and_progress():
    """验证组件连接阈值与进展。"""
    v, f = two_disks()
    mesh = meshfix.MeshFix(v, f)
    assert mesh.join_components(max_distance=.19) == 0
    assert mesh.join_components(max_distance=.21) == 1
    assert len(mesh.to_numpy()[1]) == len(f) + 2
    assert mesh.join_components(max_distance=100) == 0


def test_join_skips_single_component(tetra):
    """验证单组件不需连接。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    assert meshfix.MeshFix(v, f[:-1]).join_components() == 0


def test_fill_does_not_remove_other_components(tetra):
    """验证补洞不删除其他组件。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    both = np.vstack([v, v + 5])
    faces = np.vstack([f[:-1], f + len(v)])
    mesh = meshfix.MeshFix(both, faces)
    assert mesh.fill_holes()
    assert len(mesh.to_numpy()[1]) == 8


def test_remove_small_components_is_independent(tetra):
    """验证删除组件职责独立。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    mesh = meshfix.MeshFix(np.vstack([v, v+5]), np.vstack([f, f[:1]+4]))
    assert mesh.remove_small_components() == 1
    assert len(mesh.to_numpy()[1]) == 4


def test_area_threshold_can_remove_all_components(tetra):
    """验证面积阈值可删除全部组件。
    
    Args:
        tetra: 四面体测试网格。
    """
    mesh = meshfix.MeshFix(*tetra)
    assert mesh.remove_small_components(min_area=100) == 1
    assert mesh.to_numpy()[1].shape == (0, 3)
    assert not mesh.fill_holes()
    assert mesh.clean()
    assert mesh.join_components() == 0
    assert mesh.remove_small_components() == 0


@pytest.mark.parametrize("stride", [1, -1])
def test_strided_input(tetra, stride):
    """验证非连续数组。
    
    Args:
        tetra: 四面体测试网格。
        stride: 数组切片步长。
    """
    v, f = tetra
    backing = np.zeros((4, 6))
    backing[:, ::2] = v
    a, b = meshfix.MeshFix(backing[:, ::2], f[::stride]).to_numpy()
    np.testing.assert_array_equal(a, v)
    np.testing.assert_array_equal(b, f[::stride])


@pytest.mark.parametrize("bad", [-1, 4, 2**32])
def test_invalid_face_indices(tetra, bad):
    """验证非法面索引。
    
    Args:
        tetra: 四面体测试网格。
        bad: 非法输入值。
    """
    v, f = tetra
    f = f.astype(np.int64)
    f[0, 0] = bad
    with pytest.raises(ValueError):
        meshfix.MeshFix(v, f)


@pytest.mark.parametrize("v,f", [
    (np.empty((0,3)), np.empty((0,3),int)),
    (np.ones((3,2)), np.array([[0,1,2]])),
    (np.array([1.,2.,3.]), np.array([[0,1,2]])),
    (np.ones((3,3)), np.array([0,1,2])),
    (np.array([[np.nan,0,0],[1,0,0],[0,1,0]]), np.array([[0,1,2]])),
    (np.ones((3,3)), np.array([[0,0,2]])),
    (np.ones((3,3)), np.array([[0.,1.,2.]])),
])
def test_invalid_arrays(v, f):
    """验证畸形数组。
    
    Args:
        v: 顶点数组。
        f: 三角面数组。
    """
    with pytest.raises(ValueError):
        meshfix.MeshFix(v, f)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_threshold_is_rejected_before_modification(tetra, value):
    """验证修改前拒绝非法阈值。
    
    Args:
        tetra: 四面体测试网格。
        value: 待测阈值。
    """
    mesh = meshfix.MeshFix(*tetra)
    with pytest.raises(ValueError):
        mesh.join_components(value)
    with pytest.raises(ValueError):
        mesh.remove_small_components(value)
    np.testing.assert_array_equal(mesh.to_numpy()[1], tetra[1])


def test_no_repair_preserves_arrays_and_unused_vertices(tetra):
    """验证禁用修复保留孤立点。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    v = np.vstack([v, [8., 9., 10.]])
    f = f[::-1].copy()
    f[0] = f[0, ::-1]
    a, b = meshfix.mesh_fix(v, f, remove_small=False, fill_holes=False, clean=False)
    np.testing.assert_array_equal(a, v)
    np.testing.assert_array_equal(b, f)
    assert not np.shares_memory(a, v)
    assert not np.shares_memory(b, f)


def test_nonmanifold_edge_is_accepted_for_topology_operations():
    """验证非流形边可进入拓扑处理。"""
    v = np.array([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]], dtype=float)
    f = np.array([[0,1,2],[1,0,3],[0,1,4]])
    mesh = meshfix.MeshFix(v, f)
    # A zero-distance join request builds the representable TMesh topology.
    mesh.join_components(max_distance=0)
    a, b = mesh.to_numpy()
    assert len(b) >= 3
    assert b.min() >= 0 and b.max() < len(a)


def test_objects_have_independent_lifetime(tetra):
    """验证独立对象生命周期。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    a = meshfix.MeshFix(v, f[:-1])
    b = meshfix.MeshFix(v, f[:-1])
    assert a.fill_holes()
    del a
    gc.collect()
    assert b.fill_holes()


def test_only_algorithm_api_is_exported():
    """验证仅导出正式算法接口。"""
    assert meshfix.__all__ == ["MeshFix", "mesh_fix"]
    for name in ("Mesh", "load_mesh", "save_mesh", "file_fix", "mesh_from_numpy", "release_mesh"):
        assert not hasattr(meshfix, name)
        assert not hasattr(meshfix.meshfix, name)


@pytest.mark.parametrize("vertices,faces", [
    (np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]), np.array([[0,1,2]])),
    (np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.]]), np.array([[0,1,2]])),
    (np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.],
               [0.,-.5,-1.],[0.,-.5,1.],[0.,.5,0.]]),
     np.array([[0,1,2],[3,4,5]])),
])
def test_pathological_cleanup_does_not_crash(vertices, faces):
    """验证异常网格清理不崩溃。
    
    Args:
        vertices: 顶点数组。
        faces: 三角面数组。
    """
    # The only faces may be removed by native cleanup. False or a normal
    # exception is acceptable; a native abort or a successful empty result is not.
    for _ in range(5):
        mesh = meshfix.MeshFix(vertices, faces)
        try:
            success = mesh.clean()
        except (RuntimeError, ValueError):
            continue
        v, f = mesh.to_numpy()
        assert v.shape[1] == f.shape[1] == 3
        assert np.isfinite(v).all()
        if f.size:
            assert f.min() >= 0 and f.max() < len(v)
        else:
            assert not success


def test_repeat_native_operations(tetra):
    """验证重复原生修复。
    
    Args:
        tetra: 四面体测试网格。
    """
    v, f = tetra
    for i in range(100):
        mesh = meshfix.MeshFix(v, f[:-1])
        assert mesh.fill_holes()
        assert mesh.clean()
        assert not mesh.fill_holes()
        assert len(mesh.to_numpy()[1]) == 4
        assert mesh.remove_small_components() == 0
        assert mesh.join_components() == 0


# Run native stress scenarios in child processes: an abort or hang becomes a
# failing test with its reproducible scenario rather than killing pytest.
@pytest.mark.parametrize("scenario,timeout", [
    ("lifetime", 90),
    ("threads", 90),
    ("pathological", 90),
    ("grid", 100),
    ("million", 110),
])
def test_native_stress_subprocess(scenario, timeout, capsys):
    """隔离执行原生压力测试。
    
    Args:
        scenario: 压力测试场景。
        timeout: 超时秒数。
        capsys: pytest 输出捕获工具。
    """
    import os
    from pathlib import Path
    import subprocess
    import sys

    if scenario == "million" and not (os.environ.get("MESHFIX_STRESS_MILLION") == "1" or (
        sys.platform.startswith("linux") and sys.version_info[:2] == (3,12)
        and os.environ.get("CI") and not os.environ.get("ASAN_OPTIONS")
    )):
        pytest.skip("million-face stress runs on Linux release CI or explicit opt-in")
    script = Path(__file__).with_name("meshfix_stress.py")
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", str(script), scenario],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=timeout,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert result.returncode == 0, (
        f"{scenario}: process exit {result.returncode}\n{result.stdout[-12000:]}"
    )
    reports = [line for line in result.stdout.splitlines() if "STRESS_RESULT " in line]
    assert reports, f"{scenario}: missing stress report"
    with capsys.disabled():
        print(reports[-1], flush=True)
