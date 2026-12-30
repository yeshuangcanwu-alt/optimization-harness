# Optimization Harness · 梯度下降与 Armijo 回溯

每次搜索步长时，从上一步的经验出发，能省下多少次函数计算？这个 Python 项目在二维二次函数和 Rosenbrock 函数上比较固定步长、标准 Armijo 回溯和带梯度范数反馈的 Armijo 回溯。

How many function evaluations can we save by reusing information from the last step? This Python project compares fixed-step gradient descent, standard Armijo backtracking, and a gradient-norm feedback variant on two-dimensional quadratic and Rosenbrock problems.

## 方法与结果 / Method and results

标准方法每轮从 1 开始试步长。反馈方法根据相邻两轮的梯度范数比调整上次接受的步长，调整倍数限制在 0.5 到 2 之间。两种方法都要求实际接受的步长满足 Armijo 充分下降条件。

Standard backtracking starts at 1 each time. The feedback variant scales the previous accepted step by the ratio of consecutive gradient norms, clipped to [0.5, 2]. Both apply the same Armijo sufficient-decrease test.

| 方法 / Method | 开发集函数计算次数 / Function calls | 开发集迭代次数 / Iterations | 确认集函数计算次数 / Confirmation calls |
| --- | ---: | ---: | ---: |
| 固定步长 / Fixed step | 23,251 | 23,250 | 22,864.5 |
| 标准回溯 / Armijo | 106,506 | 10,704 | 110,708.5 |
| 梯度反馈 / Feedback Armijo | 12,047 | 12,033 | 12,673 |

表中为中位数。开发集有 8 组问题与起点，确认集另有 4 组。反馈方法在开发集上比标准回溯少用约 88.7% 的函数计算，但多迭代约 12.4%。这些结果无法说明运行时间一定更短。

Values are medians across eight development cases and four separate confirmation cases. On the development set, feedback reduced median function calls by 88.7% compared with standard Armijo, at the cost of 12.4% more iterations. Wall-clock speed was not measured.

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

- [实验报告 / Report in Chinese](REPORT.md)
- [算法 / Algorithms](algorithms.py) · [测试问题 / Problems](problems.py) · [实验配置 / Experiment settings](runner.py)
- [结果验证 / Verification](verifier.py) · [指标汇总 / Metrics](evaluator.py) · [单元测试 / Tests](tests/test_basic.py)

## AI 使用说明 / AI disclosure

本课程项目使用 AI 辅助设计步长策略、编写代码、核对数学条件和整理报告。发布准备阶段使用 OpenAI Codex 编写双语文档、筛选文件、运行测试并复现实验。表格数据来自程序运行。运行项目无需 AI 服务或 API 密钥。

AI assisted with the step-size strategy, implementation, mathematical checks, and report. OpenAI Codex helped prepare bilingual documentation, select files for release, run tests, and reproduce the experiments. The table reports program outputs. Running the project requires no AI service or API key.
