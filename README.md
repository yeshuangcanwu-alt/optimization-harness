# Optimization Harness · 梯度下降与 Armijo 回溯

每次搜索步长时，从上一步的经验出发，能省下多少次函数计算？这个 Python 项目在二维二次函数和 Rosenbrock 函数上比较固定步长、标准 Armijo 回溯和带梯度范数反馈的 Armijo 回溯。

How many function evaluations can we save by reusing information from the last step? This Python project compares fixed-step gradient descent, standard Armijo backtracking, and a gradient-norm feedback variant on two-dimensional quadratic and Rosenbrock problems.

## 方法与结果 / Method and results

标准方法每轮从 1 开始试步长。反馈方法根据相邻两轮的梯度范数比调整上次接受的步长，调整倍数限制在 0.5 到 2 之间。两种方法都要求实际接受的步长满足 Armijo 充分下降条件。

Standard backtracking starts at 1 each time. The feedback variant scales the previous accepted step by the ratio of consecutive gradient norms, clipped to [0.5, 2]. Both apply the same Armijo sufficient-decrease test.

![开发集和确认集的函数计算次数及迭代次数中位数 / Median function evaluations and iterations](figures/cost.png)

每组上方的彩条表示函数计算次数，下方的灰条表示迭代次数。一次迭代可能尝试多个步长，每次试探都要计算目标函数。

Colored bars count function evaluations and gray bars count iterations. A single iteration can try several step sizes, each requiring another objective evaluation.

| 方法 / Method | 开发集函数计算次数 / Function calls | 开发集迭代次数 / Iterations | 确认集函数计算次数 / Confirmation calls |
| --- | ---: | ---: | ---: |
| 固定步长 / Fixed step | 23,251 | 23,250 | 22,864.5 |
| 标准回溯 / Armijo | 106,506 | 10,704 | 110,708.5 |
| 梯度反馈 / Feedback Armijo | 12,047 | 12,033 | 12,673 |

表中为中位数。开发集有 8 组问题与起点，确认集另有 4 组。反馈方法在开发集上比标准回溯少用约 88.7% 的函数计算，但多迭代约 12.4%。这些结果无法说明运行时间一定更短。

Values are medians across eight development cases and four separate confirmation cases. On the development set, feedback reduced median function calls by 88.7% compared with standard Armijo, at the cost of 12.4% more iterations. Wall-clock speed was not measured.

## 从同一起点出发 / Starting from the same point

![三种方法从同一起点趋近最小值点的轨迹和收敛曲线 / Paths and convergence on a quadratic](figures/paths.png)

左图中，三种方法从圆点 (−3, 4) 出发，沿不同路径接近星号标出的最小值点 (1, −2)。浅色等高线上各点的函数值相同。右图用对数刻度展示函数值的下降过程，横轴每前进一格代表 20 次迭代。

在这个条件数为 10 的二次函数上，标准 Armijo 用了 **61 次迭代、206 次函数计算**，反馈法用了 **65 次迭代、78 次函数计算**。反馈法多走了 4 步，却少算了 128 次目标函数。这里只展示[开发集的第一个算例](experiments/results.json)，上图汇总了全部算例。

The paths on the left start at (−3, 4) and approach the star at (1, −2). Each pale contour connects points of equal objective value. The right panel plots the objective on a logarithmic scale against iteration count.

On this quadratic with condition number 10, standard Armijo took **61 iterations and 206 function evaluations**. Feedback took **65 iterations and 78 evaluations**, trading four extra steps for 128 fewer evaluations. This example uses the [first development case](experiments/results.json). The bar chart summarizes both sets.

## 复现 / Reproduce

在项目根目录中使用 Python 3.10 或更高版本。建议使用虚拟环境。运行以下命令安装 NumPy、执行测试并重新生成实验结果。

From the project root, use Python 3.10 or newer, preferably in a virtual environment. Run the commands below to install NumPy, run the tests, and regenerate the results.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
```

程序会重写 [experiments](experiments/) 中的结果。每次运行在梯度范数不超过 1e-6 或达到 100,000 次迭代时停止。实验使用固定起点，无需随机种子。

The program overwrites the files in [experiments](experiments/). Each run stops when the gradient norm reaches 1e-6 or less, or after 100,000 iterations. All starting points are fixed.

若要重新生成两张图，运行以下命令。只有绘图需要 Matplotlib。[绘图脚本](plot_results.py) 读取汇总数据，并按原配置重跑第一个算例。

To regenerate both figures, run the commands below. Only plotting requires Matplotlib. The [script](plot_results.py) reads the summaries and reruns the first case using the original settings.

```bash
python -m pip install "matplotlib>=3.6"
python plot_results.py
```

- [实验报告 / Report in Chinese](REPORT.md)
- [算法 / Algorithms](algorithms.py) · [测试问题 / Problems](problems.py) · [实验配置 / Experiment settings](runner.py)
- [结果验证 / Verification](verifier.py) · [指标汇总 / Metrics](evaluator.py) · [单元测试 / Tests](tests/test_basic.py)

## AI 使用说明 / AI disclosure

本课程项目使用 AI 辅助设计步长策略、编写代码、核对数学条件和整理报告。发布准备阶段使用 OpenAI Codex 编写双语文档和绘图脚本、筛选文件、运行测试并复现实验。图表数据来自程序运行。运行项目无需 AI 服务或 API 密钥。

AI assisted with the step-size strategy, implementation, mathematical checks, and report. OpenAI Codex helped prepare bilingual documentation and plotting code, select files for release, run tests, and reproduce the experiments. The figures and table use program outputs. Running the project requires no AI service or API key.
