"""MeshFix 原生崩溃、超时及内存压力测试。

每个场景独立进程运行；真实模型通过本地 NPZ 提供顶点及三角面，不包含患者数据。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sindre_bind.geometry.meshfix import MeshFix


def tetra():
    """构造四面体网格。
    
    Returns:
        顶点与三角面数组。
    """
    return (np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
            np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]], dtype=np.int32))


def validate(v, f):
    """检查网格输出形状、有限性及索引。
    
    Args:
        v: 顶点数组。
        f: 三角面数组。
    """
    assert v.ndim == f.ndim == 2 and v.shape[1] == f.shape[1] == 3
    assert np.isfinite(v).all()
    if f.size:
        assert f.min() >= 0 and f.max() < len(v)
        assert np.all(f[:,0] != f[:,1])
        assert np.all(f[:,1] != f[:,2])
        assert np.all(f[:,0] != f[:,2])


def rss_bytes():
    """读取 Linux 进程当前 RSS。
    
    Returns:
        驻留内存字节数，非 Linux 返回 None。
    """
    if sys.platform.startswith("linux"):
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


def cycle(i):
    """执行一次独立网格修复及输出校验。
    
    Args:
        i: 循环编号，用于坐标偏移。
    """
    v, f = tetra()
    v += i % 7
    mesh = MeshFix(v, f[:-1])
    if i % 2:
        result = mesh.fill_holes(return_patch=True)
        assert result["is_success"] and result["num_holes"] == 1
        patch = result["patches"][0]
        validate(result["vertices"], result["faces"][patch["face_indices"]])
        boundary = result["vertices"][patch["boundary_indices"]]
        assert boundary.shape == (4, 3)
        np.testing.assert_array_equal(boundary[0], boundary[-1])
    else:
        assert mesh.fill_holes()
    assert mesh.clean()
    assert not mesh.fill_holes()
    empty = mesh.fill_holes(return_patch=True)
    assert empty["is_success"] and empty["num_holes"] == 0 and not empty["patches"]
    assert mesh.join_components() == 0
    a, b = mesh.to_numpy()
    validate(a,b)
    assert len(b) == 4
    if i % 2:
        # 原生对象销毁后，返回数组仍应有效。
        del mesh
        validate(result["vertices"], result["faces"][patch["face_indices"]])
        np.testing.assert_array_equal(boundary[0], boundary[-1])


def lifetime():
    """连续调用并抽样监测进程内存。
    
    Returns:
        循环数量和 RSS 记录。
    """
    for i in range(200):
        cycle(i)
    gc.collect()
    start = rss_bytes()
    samples = []
    for i in range(1000):
        cycle(i)
        if (i+1) % 100 == 0:
            gc.collect()
            samples.append(rss_bytes())
    if start is not None and not os.environ.get("ASAN_OPTIONS"):
        # RSS 只是粗略泄漏检查，分配器可能缓存页面，预热后允许 32 MiB 增量。
        assert samples[-1] - start < 32 * 1024**2, samples
    return {"cycles":1000, "rss_start":start, "rss_samples":samples}


def threads():
    """使用四个工作线程重复调用修复接口。
    
    Returns:
        线程及操作数量。
    """
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cycle, range(200)))
    return {"threads":4, "operations":200}


def grid(n):
    """生成带一个内部孔洞的规则曲面网格。
    
    Args:
        n: 每轴网格顶点数。
    
    Returns:
        顶点与三角面数组。
    """
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    v = np.column_stack((x.ravel(), y.ravel(), .1*np.sin(x.ravel()/20)*np.cos(y.ravel()/20)))
    i = np.arange(n*n, dtype=np.int32).reshape(n,n)[:-1,:-1].ravel()
    f = np.vstack((np.column_stack((i,i+1,i+n+1)), np.column_stack((i,i+n+1,i+n))))
    # 删除一个内部三角面，保留外侧长边界。
    hole = (n//2)*(n-1) + n//2
    f = np.delete(f, hole, axis=0)
    return v, f


def grid_case(n):
    """验证指定规模网格的局部补洞及组件操作。
    
    Args:
        n: 每轴网格顶点数。
    
    Returns:
        输入输出规模及 RSS 指标。
    """
    v,f = grid(n)
    mesh = MeshFix(v,f)
    result = mesh.fill_holes(max_edges=3, return_patch=True)
    assert result["is_success"] and result["num_holes"] == 1
    patch = result["patches"][0]
    validate(result["vertices"], result["faces"][patch["face_indices"]])
    assert result["vertices"][patch["boundary_indices"]].shape == (4, 3)
    np.testing.assert_array_equal(result["vertices"][patch["boundary_indices"]][0], result["vertices"][patch["boundary_indices"]][-1])
    a,b = mesh.to_numpy()
    validate(a,b)
    assert len(b) == len(f)+1
    assert not mesh.fill_holes(max_edges=3)
    assert mesh.remove_small_components() == 0
    assert mesh.join_components() == 0
    return {"input_vertices":len(v), "input_faces":len(f), "output_faces":len(b), "rss":rss_bytes()}


def pathological():
    """运行固定随机种子的异常网格测试并验证失败后恢复。
    
    Returns:
        种子数、调用次数及可控异常数量。
    """
    errors = 0
    calls = 0
    for seed in range(24):
        rng = np.random.default_rng(seed)
        v,f = tetra()
        v = v @ rng.normal(size=(3,3)) + rng.normal(size=3)
        if seed % 6 == 0:
            v[1] = v[0]                     # coincident vertices
        elif seed % 6 == 1:
            v[2] = (v[0]+v[1])/2           # collinear face
        elif seed % 6 == 2:
            f = np.vstack((f, f[0]))         # duplicate / nonmanifold edge
        elif seed % 6 == 3:
            v = np.vstack((v, v+.13))        # intersecting components
            f = np.vstack((f, f+4))
        elif seed % 6 == 4:
            f[0] = f[0,::-1]                # inconsistent orientation
        else:
            f = f[:-1]                     # open boundary
        f = f[rng.permutation(len(f))]
        for op in ("fill", "fill_patch", "clean", "join", "repair"):
            print(f"seed={seed} operation={op}", flush=True)
            calls += 1
            try:
                mesh = MeshFix(v,f)
                if op == "fill":
                    mesh.fill_holes(max_edges=12)
                elif op == "fill_patch":
                    result = mesh.fill_holes(max_edges=12, return_patch=True)
                    assert result["num_holes"] == len(result["patches"])
                    for patch in result["patches"].values():
                        validate(result["vertices"], result["faces"][patch["face_indices"]])
                        boundary = result["vertices"][patch["boundary_indices"]]
                        assert boundary.ndim == 2 and boundary.shape[1] == 3
                        assert len(boundary) >= 4 and np.isfinite(boundary).all()
                        np.testing.assert_array_equal(boundary[0], boundary[-1])
                elif op == "clean":
                    mesh.clean()
                elif op == "join":
                    mesh.join_components(max_distance=.5)
                else:
                    mesh.repair(remove_small=False)
            except (ValueError, RuntimeError):
                errors += 1
                continue
            validate(*mesh.to_numpy())
        # 失败场景不能破坏后续调用的原生全局状态。
        cycle(seed)
    return {"seeds":24, "native_calls":calls, "controlled_errors":errors}


def real_case(path, operation):
    """从本地 NPZ 加载真实网格并执行指定操作。
    
    Args:
        path: NPZ 文件路径。
        operation: 修复操作名称。
    
    Returns:
        操作结果、网格规模及内存，或可控异常记录。
    """
    with np.load(path, allow_pickle=False) as data:
        v, f = data["vertices"], data["faces"]
    mesh = MeshFix(v,f)
    try:
        if operation == "fill":
            result = mesh.fill_holes(max_edges=100)
        elif operation == "clean":
            result = mesh.clean()
        elif operation == "join":
            result = mesh.join_components(max_distance=.5)
        else:
            mesh.repair(remove_small=False)
            result = True
    except (ValueError, RuntimeError) as exc:
        return {"case":str(path), "operation":operation, "controlled_error":str(exc)}
    a,b = mesh.to_numpy()
    validate(a,b)
    return {"case":str(path),"operation":operation,"result":result,
            "input_faces":len(f),"output_faces":len(b),"rss":rss_bytes()}


def main():
    """解析参数，执行指定压力场景并输出 JSON 指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["lifetime","threads","pathological","grid","million","real"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--operation", choices=["fill","clean","join","repair"], default="fill")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.scenario == "real":
        if args.input is None:
            parser.error("real requires --input")
        result = real_case(args.input,args.operation)
    elif args.scenario == "million":
        result = grid_case(709)  # 1,002,527 triangles after removing one face
    elif args.scenario == "grid":
        result = grid_case(225)  # 100,351 faces
    else:
        result = globals()[args.scenario]()
    result["seconds"] = round(time.perf_counter()-started,3)
    print("STRESS_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
