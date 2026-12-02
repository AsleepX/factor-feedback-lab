# 基于沪深300的多智能体因子研究与调仓决策

A4 中文单栏课程报告，主文件为 main.tex，中英文摘要和正文在 sections/ 下。插图在 figures/ 下，其中架构图为可编辑的 TikZ 源码。参考文献使用 BibTeX 的 plain 样式。

在装有中文支持的 TeX Live 或 MacTeX 环境中，解压后在本目录运行

    latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex

输出为 main.pdf。在在线 LaTeX 编辑器中将 main.tex 设为主文件并选择 XeLaTeX。缺少 Times New Roman 或 Arial 时，源码会自动选择 TeX Gyre Termes 或 TeX Gyre Heros。复算量化实验的命令与证据文件索引在论文附录中。
