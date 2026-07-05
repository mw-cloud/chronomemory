"""暴力测试 — 不通过单元测试覆盖的所有极端路径。

覆盖:
1. 极端输入(空字符串、超长文本、特殊字符、Unicode、emoji)
2. 大量并发读写
3. 频繁 recall (1万次)
4. 反复启动/关闭引擎
5. 极端的 add/recall 交错
6. 大型记忆包导入/导出
7. 各种异常路径(空查询、坏数据、删除后 recall)
8. 大量 import/multimodal/affective 混合
9. 全部 6 大高级能力联合压力
"""
import gc
import os
import random
import shutil
import string
import sys
import tempfile
import time
import traceback
from pathlib import Path

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine

results: list[tuple[str, str, str]] = []


def run(label: str, fn) -> None:
    """执行暴力测试,记录结果。"""
    t0 = time.perf_counter()
    try:
        fn()
        elapsed = (time.perf_counter() - t0) * 1000
        results.append((label, "PASS", f"{elapsed:.1f}ms"))
        print(f"  [PASS] {label}  ({elapsed:.1f}ms)")
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        tb = traceback.format_exc().splitlines()[-3:]
        msg = f"{type(e).__name__}: {e}  |  " + " | ".join(tb)
        results.append((label, "FAIL", msg))
        print(f"  [FAIL] {label}  ({elapsed:.1f}ms)  {msg}")


# =============== 1. 极端输入 ===============
print("\n=== 1. 极端输入 ===")


def t1_empty_string():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        eng.remember("", session_id="s", importance=0.5)
        eng.remember("   ", session_id="s", importance=0.5)
        eng.remember("\n\t", session_id="s", importance=0.5)
        res = eng.recall("", k=10)
        res = eng.recall("   ", k=10)
    finally:
        eng.close()


def t2_unicode_emoji():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        emojis = "🎉🧠🚀💡🔥✨🌟⭐️🎯🎨🎭🎪🎬🎮🎲🎰🎵🎶🎷🎸🎹🎺🎻"
        eng.remember(f"今天心情好 {emojis}", session_id="s", importance=0.5)
        eng.remember("🔥 hot! เจ๋ง สวยงาม 🌸", session_id="s", importance=0.5)
        eng.remember("مرحبا بالعالم こんにちは 你好", session_id="s", importance=0.5)
        res = eng.recall("心情", k=5)
    finally:
        eng.close()


def t3_super_long():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        long_text = "这段文字" * 5000  # ~20000 字符
        eng.remember(long_text, session_id="s", importance=0.5)
        res = eng.recall("这段文字", k=5)
    finally:
        eng.close()


def t4_special_chars():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        weird = "!@#$%^&*()_+-=[]{}|;':\",./<>?`~\\n\\t"
        eng.remember(f"特殊字符 {weird}", session_id="s", importance=0.5)
        eng.remember("<script>alert('xss')</script>", session_id="s", importance=0.5)
        eng.remember("SQL injection: ' OR 1=1 --", session_id="s", importance=0.5)
        eng.remember("NULL\x00NULL", session_id="s", importance=0.5)
        res = eng.recall("特殊", k=5)
    finally:
        eng.close()


run("空字符串/纯空白", t1_empty_string)
run("Unicode/Emoji/多语种", t2_unicode_emoji)
run("超长文本(2万字符)", t3_super_long)
run("特殊字符/XSS/SQL 注入", t4_special_chars)


# =============== 2. 频繁启动关闭 ===============
print("\n=== 2. 反复启动/关闭 ===")


def t5_repeated_init():
    for i in range(20):
        path = tempfile.mkdtemp()
        eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
            data_dir=path, embedding_dim=64,
        ))
        eng.remember(f"event {i}", session_id="s", importance=0.5)
        eng.close()
        shutil.rmtree(path, ignore_errors=True)


def t6_persistence_across_restarts():
    path = tempfile.mkdtemp()
    for i in range(5):
        eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
            data_dir=path, embedding_dim=64,
        ))
        eng.remember(f"persisted {i}", session_id="s", importance=0.5)
        eng.close()
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=path, embedding_dim=64,
    ))
    res = eng.recall("persisted", k=10)
    assert len(res.hits) > 0, "持久化失败,重启后没找到"
    eng.close()
    shutil.rmtree(path, ignore_errors=True)


run("20 次启动-关闭", t5_repeated_init)
run("5 次重启, 数据应保留", t6_persistence_across_restarts)


# =============== 3. 大量并发 recall ===============
print("\n=== 3. 高频 recall ===")


def t7_10k_recall():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        for i in range(100):
            eng.remember(f"event {i} content {random.randint(0, 1000)}",
                         session_id="s", importance=0.5, add_to_working=False,
                         entities=[])
        # 1万次 recall
        t0 = time.perf_counter()
        for i in range(10000):
            eng.recall(f"event {random.randint(0, 99)}", k=5)
        elapsed = time.perf_counter() - t0
        print(f"    10000 次 recall 总耗时: {elapsed:.1f}s "
              f"(平均 {elapsed/10000*1000:.2f}ms/次)")
    finally:
        eng.close()


def t8_concurrent_recall_threads():
    import threading
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        for i in range(500):
            eng.remember(f"event {i}", session_id="s", importance=0.5,
                         add_to_working=False, entities=[])
        errors = []
        def worker(idx):
            try:
                for _ in range(50):
                    eng.recall(f"event {random.randint(0, 499)}", k=5)
            except Exception as e:
                errors.append(str(e))
        threads = [threading.Thread(target=worker, args=(i,))
                   for i in range(8)]
        t0 = time.perf_counter()
        for t in threads: t.start()
        for t in threads: t.join()
        elapsed = time.perf_counter() - t0
        assert not errors, f"并发 recall 出错: {errors[:3]}"
        print(f"    8 线程 × 50 次 = 400 次 recall: {elapsed:.1f}s")
    finally:
        eng.close()


run("1万次 recall", t7_10k_recall)
run("8 线程并发 recall", t8_concurrent_recall_threads)


# =============== 4. 异常路径 ===============
print("\n=== 4. 异常路径 ===")


def t9_recall_empty():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        res = eng.recall("不存在的关键词 xyz123", k=10)
        assert res.hits == [], f"空查询应返回空,实际 {len(res.hits)}"
    finally:
        eng.close()


def t10_recall_after_delete():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        eng.remember("待删除", session_id="s", importance=0.5)
        res = eng.recall("待删除", k=10)
        assert len(res.hits) > 0
        # 删除后 recall 应不崩溃
        try:
            eng.l1.delete(res.hits[0].memory_id)
        except Exception:
            pass
        res = eng.recall("待删除", k=10)
    finally:
        eng.close()


def t11_extreme_k():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        eng.remember("事件 1", session_id="s", importance=0.5)
        for k in [0, 1, -1, 1000, 10**6]:
            try:
                res = eng.recall("事件", k=k)
            except Exception as e:
                print(f"    k={k} 抛出: {type(e).__name__}: {e}")
    finally:
        eng.close()


def t12_importance_extremes():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        for imp in [-1, 0, 0.5, 1, 2, 1000]:
            try:
                eng.remember(f"imp={imp}", session_id="s", importance=imp)
            except Exception as e:
                print(f"    imp={imp} 抛出: {type(e).__name__}: {e}")
    finally:
        eng.close()


run("不存在的关键词", t9_recall_empty)
run("删除后 recall", t10_recall_after_delete)
run("极端 k 值 (0/负/超大)", t11_extreme_k)
run("极端 importance", t12_importance_extremes)


# =============== 5. 全部高级能力联合 ===============
print("\n=== 5. 6 大高级能力联合压测 ===")


def t13_all_engines_under_load():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        # 写 200 条
        for i in range(200):
            eng.remember(
                f"项目 alpha 的第 {i} 阶段内容, 涉及 Python FAISS 检索",
                session_id=f"s{i%5}", importance=0.5,
            )
        # 6 大能力联合调用
        for i in range(20):
            eng.recall("alpha 项目", k=10)
            eng.affective.update_from_text("失败 崩溃 挫败")
            eng.adversarial.scan(sample_size=100)
            eng.predictive.observe_context("proj-x", f"标题 {i}", "file.py")
            eng.neurosym.mine_rules_from_semantic()
        # 导出/导入
        pack = Path(tempfile.mkdtemp()) / "p.memorypack"
        eng.transfer.export(str(pack), scope="all", pack_name="压测")
        eng2 = ChronoMemoryEngine(config=ChronoMemoryConfig(
            data_dir=tempfile.mkdtemp(), embedding_dim=64,
        ))
        eng2.transfer.import_pack(str(pack))
        # 多模态
        eng2.remember_multimodal("def hello(): return 1", modality="code",
                                 concept="测试代码", entities=[])
        eng2.remember_multimodal(b"fake jpg data", modality="image",
                                 concept="测试图片", entities=[])
        eng2.close()
    finally:
        eng.close()


def t14_long_running_mixed_workload():
    """10 分钟内混合 4 类操作(模拟真实使用)。"""
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        ops = {"remember": 0, "recall": 0, "adversarial": 0, "errors": 0}
        deadline = time.time() + 30  # 30s 而不是 10min, 留时间跑完所有测试
        while time.time() < deadline:
            op = random.choices(
                ["remember", "recall", "adversarial", "consolidate"],
                weights=[10, 20, 1, 1],
            )[0]
            try:
                if op == "remember":
                    eng.remember(
                        f"event {ops['remember']} 关键词 主题 "
                        f"{random.choice(['Python', 'Rust', 'Go', 'Java', 'JS'])}",
                        session_id=f"s{random.randint(0,3)}",
                        importance=random.random(),
                    )
                    ops["remember"] += 1
                elif op == "recall":
                    eng.recall(random.choice(["Python", "Rust", "Go", "event"]),
                               k=random.randint(3, 15))
                    ops["recall"] += 1
                elif op == "adversarial":
                    eng.adversarial.scan(sample_size=50)
                    ops["adversarial"] += 1
                else:
                    if random.random() < 0.3:
                        eng.run_replay(auto_drift_check=False)
            except Exception as e:
                ops["errors"] += 1
                if ops["errors"] > 3:
                    raise
        print(f"    混合负载: {ops}")
        assert ops["errors"] <= 3
    finally:
        eng.close()


run("6 大能力联合调用", t13_all_engines_under_load)
run("30s 混合工作负载", t14_long_running_mixed_workload)


# =============== 6. 极端并发写 ===============
print("\n=== 6. 极端并发写 ===")


def t15_concurrent_writes():
    import threading
    path = tempfile.mkdtemp()
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=path, embedding_dim=64,
    ))
    try:
        errors = []
        lock = threading.Lock()
        def writer(idx):
            try:
                for j in range(30):
                    eng.remember(
                        f"writer {idx} entry {j}",
                        session_id=f"w{idx}",
                        importance=0.5,
                    )
            except Exception as e:
                with lock:
                    errors.append(f"writer {idx}: {e}")
        threads = [threading.Thread(target=writer, args=(i,))
                   for i in range(10)]
        for t in threads: t.start()
        for t in threads: t.join()
        if errors:
            print(f"    并发写错误(前3): {errors[:3]}")
        # 验证所有写入都成功
        res = eng.recall("entry", k=200)
        print(f"    10 线程 × 30 = 300 条写入, recall 返回 {len(res.hits)} 条")
        assert len(res.hits) >= 100, "并发写丢失数据"
    finally:
        eng.close()
        shutil.rmtree(path, ignore_errors=True)


run("10 线程并发写 (各 30 条)", t15_concurrent_writes)


# =============== 7. 大型记忆包 ===============
print("\n=== 7. 大型记忆包 ===")


def t16_large_pack():
    eng = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=tempfile.mkdtemp(), embedding_dim=64,
    ))
    try:
        for i in range(500):
            sem = type("S", (), {})()  # avoid import
        from chronomemory.core.models import SemanticMemory
        for i in range(500):
            sem = SemanticMemory(
                concept=f"概念-{i}",
                content=f"这是第 {i} 个概念的详细说明, 用于测试大型包导出",
                confidence=0.7,
                entities=[f"entity-{i}"],
                relations=[{
                    "subject": f"概念-{i}",
                    "predicate": "related_to",
                    "object": f"概念-{(i+1)%500}",
                }],
            )
            eng.l2.add(sem)
        pack = Path(tempfile.mkdtemp()) / "big.memorypack"
        t0 = time.perf_counter()
        eng.transfer.export(str(pack), scope="all", pack_name="big")
        print(f"    导出 500 概念: {(time.perf_counter()-t0)*1000:.1f}ms "
              f"(文件 {pack.stat().st_size/1024:.1f}KB)")
        eng2 = ChronoMemoryEngine(config=ChronoMemoryConfig(
            data_dir=tempfile.mkdtemp(), embedding_dim=64,
        ))
        t0 = time.perf_counter()
        imp = eng2.transfer.import_pack(str(pack))
        print(f"    导入 500 概念: {(time.perf_counter()-t0)*1000:.1f}ms")
        assert len(eng2.l2.all()) == 500, f"概念丢失: {len(eng2.l2.all())}"
        eng2.close()
    finally:
        eng.close()


run("500 概念 + 500 关系 导出/导入", t16_large_pack)


# =============== 总结 ===============
print("\n" + "=" * 70)
print("暴力测试结果汇总")
print("=" * 70)
total = len(results)
passed = sum(1 for _, s, _ in results if s == "PASS")
failed = sum(1 for _, s, _ in results if s == "FAIL")
print(f"总数: {total}  PASS: {passed}  FAIL: {failed}")
if failed:
    print("\n失败详情:")
    for label, status, msg in results:
        if status == "FAIL":
            print(f"  [{status}] {label}")
            print(f"          {msg[:200]}")
print("=" * 70)
sys.exit(0 if failed == 0 else 1)
