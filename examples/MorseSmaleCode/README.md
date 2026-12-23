# Morse-Smale 研究样例

原样保存两个 Python 脚本、r01 与 r08 网格及曲率表、r08 历史分区。未接入安装包。原目录未附许可声明，发布前需确认脚本和数据的授权。

在独立副本中运行，进入本目录执行 python MorseSmale.py。脚本依赖 numpy、nglpy、topopy、plyfile 和 matplotlib，默认读取 data/r08，运行会覆盖 data/r08-partitions.txt。

脚本从三角面建立邻接图，使用第一主曲率和持久性阈值 0.8 调用 topopy。原边处理假定闭合流形，开放边界及退化网格尚未验证。历史结果仅供对照。
