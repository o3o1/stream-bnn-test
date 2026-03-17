# Stream BNN Inference Integration Notes

这个仓库当前最重要的产物不是训练脚本，而是 C 侧推理实现：

- `c/src/model.c`
- `c/src/decision.c`
- `c/include/model.h`
- `c/include/decision.h`
- `c/generated/model_weights.c`

如果后续要把这套推理流程整合进别的 MCU/嵌入式工程，主要需要理解的就是这几个文件的职责、接口和调用关系。

## 1. 整体关系

可以把 C 侧拆成三层：

1. `model.c`
   - 负责逐样本流式神经网络推理
   - 输出窗口级 logits
   - 不负责长时间投票

2. `decision.c`
   - 负责把多个窗口级 logits 聚合成一个段级结果
   - 当前默认是约 `10.24s` 一次决策

3. `main.c`
   - 只是示例入口
   - 展示如何逐样本喂数据，以及如何读取 `model.c` / `decision.c` 的输出

调用关系是：

```text
raw int16 sample stream
    -> decision_process_sample()
        -> model_process_sample()
            -> window-level logits
        -> segment-level accumulation
    -> final segment prediction
```

## 2. `model.c` 是干什么的

文件：

- `c/src/model.c`
- `c/include/model.h`

这层只负责“窗口级”推理，也就是：

- 输入：逐个到来的原始 `int16` 音频样本
- 输出：当累计到一个有效窗口时，给出该窗口的 `logits`

### 2.1 这层内部做了什么

`model.c` 内部完成了整条流式前端和网络前向：

1. 一阶高通
2. 前 `200` 个样本 warmup 跳过
3. `4096/2048` 的窗口门控
4. `128` 点因果 `mean + MAV` 归一化
5. 三层网络前向
6. FC 输出窗口级 `logits`

所以对外部调用者来说，`model.c` 已经包含了：

- 前处理
- 特征归一化
- BNN 推理

不需要外部再单独做这些。

### 2.2 对外接口

定义在：

- `c/include/model.h`

对外只暴露两个函数：

```c
void model_init(ModelCtx *ctx);
bool model_process_sample(ModelCtx *ctx, int16_t sample, int32_t out_logits[NUM_CLASSES]);
```

#### `model_init(ModelCtx *ctx)`

作用：

- 初始化整个窗口级流式推理状态机

它会清空：

- 高通状态
- 归一化历史
- 门控状态
- 卷积缓存
- GAP 历史

调用时机：

- 在开始处理一段新的连续音频流之前调用一次

#### `model_process_sample(ModelCtx *ctx, int16_t sample, int32_t out_logits[2])`

作用：

- 输入一个新样本
- 推进一步内部状态
- 如果此时刚好形成了一个有效窗口结果，则输出窗口级 `logits`

返回值语义：

- `false`
  - 当前样本没有产出有效窗口的 logits
- `true`
  - 当前样本产出了一个有效窗口的 logits
  - `out_logits[0]` / `out_logits[1]` 有效

重要说明：

- 不是每个样本都会产生输出
- 只有在窗口边界且该窗口通过门控时才会返回 `true`

### 2.3 `ModelCtx` 里有哪些状态

`ModelCtx` 定义在：

- `c/include/model.h`

它不是一个普通参数对象，而是整个流式推理状态机。里面保存了：

- 高通滤波状态
- warmup 计数
- `4096/2048` 门控状态
- `128` 点归一化环形缓冲
- L1/L2/L3 的时序缓冲
- GAP 的滑动历史

因此：

- 同一个 `ModelCtx` 必须持续用于同一条连续音频流
- 不要在窗口之间重置它
- 只有切换到一条新的独立音频流时才重新 `model_init()`

## 3. `decision.c` 是干什么的

文件：

- `c/src/decision.c`
- `c/include/decision.h`

这层是 `model.c` 的上层包装器，负责：

- 接住 `model.c` 输出的窗口级 logits
- 在更长的时间段内做累加
- 输出最终段级分类结果

### 3.1 为什么单独拆一层

因为这部分不属于神经网络本体，而属于业务决策层。

把它单独拆出去有两个好处：

1. `model.c` 始终只管窗口级推理
2. 后续如果要改决策策略，不需要动模型推理核心

例如以后要从：

- 固定 `10.24s` 一次决策

改成：

- 更长时间段
- 滑动决策
- 加置信度门限

都只需要改 `decision.c`

### 3.2 当前决策规则

定义在：

- `c/include/decision.h`

当前段长：

```c
#define DECISION_SEGMENT_HOPS 20
#define DECISION_SEGMENT_SAMPLES (RAW_HOP_SAMPLES * DECISION_SEGMENT_HOPS)
```

也就是：

- `20 * 2048 = 40960` 样本
- 在 `4 kHz` 下约 `10.24s`

当前决策逻辑：

1. 对连续输入流逐样本调用 `decision_process_sample()`
2. 内部继续调用 `model_process_sample()`
3. 只有 `keep=1` 的窗口才参与累计
4. 一个段内把所有有效窗口的 `logits` 直接相加
5. 到段末输出一次结果
6. 如果这一段没有有效窗口，则输出 `pred = -1`

### 3.3 对外接口

```c
void decision_init(DecisionCtx *ctx);
bool decision_process_sample(
    DecisionCtx *ctx,
    int16_t sample,
    int32_t out_sum_logits[NUM_CLASSES],
    int *out_pred,
    uint16_t *out_valid_windows
);
```

#### `decision_init(DecisionCtx *ctx)`

作用：

- 初始化段级决策状态
- 同时内部调用 `model_init(&ctx->model)`

调用时机：

- 开始处理一条新的连续音频流之前调用一次

#### `decision_process_sample(...)`

作用：

- 输入一个新样本
- 推进一步段级状态
- 必要时输出这一整段的最终结果

返回值语义：

- `false`
  - 当前段还没有结束
  - 没有新的段级输出
- `true`
  - 当前段刚好结束
  - `out_sum_logits`、`out_pred`、`out_valid_windows` 有效

输出参数含义：

- `out_sum_logits`
  - 这一整段里所有有效窗口 logits 的和
- `out_pred`
  - 这一段的最终类别
  - 如果 `out_valid_windows == 0`，则为 `-1`
- `out_valid_windows`
  - 这一段里实际参与投票的窗口数

### 3.4 `DecisionCtx` 里保存了什么

`DecisionCtx` 定义在：

- `c/include/decision.h`

它包含：

- 一个内嵌的 `ModelCtx model`
- 当前段内已累计的样本数
- 当前段的 `sum_logits`
- 当前段内有效窗口数

也就是说：

- `decision.c` 是在 `model.c` 的基础上再包一层状态机

## 4. `main.c` 是如何使用它们的

文件：

- `c/src/main.c`

这不是库代码，而是示例程序。

它主要用来演示：

- 如何逐样本读取音频
- 如何调用 `decision_process_sample()` 得到段级结果
- 如何在调试时改用 `model_process_sample()` 看窗口级输出

### 4.1 默认模式：段级输出

现在 `main.c` 的默认行为就是段级模式。

#### 随机输入示例

```bash
./build/bnn
```

内部流程：

1. 创建 `DecisionCtx`
2. `decision_init(&ctx)`
3. 每生成一个随机样本，就调用一次 `decision_process_sample()`
4. 当它返回 `true` 时打印一行段级结果

输出列：

- `sample_idx`
- `valid_windows`
- `logit0`
- `logit1`
- `pred`

#### 文本输入示例

```bash
./build/bnn input.txt
```

要求：

- `input.txt` 每行一个 `int16` 样本

#### 二进制输入示例

```bash
./build/bnn --input-bin input_int16le.bin
```

要求：

- 原始小端 `int16` 连续音频流

### 4.2 窗口级调试模式

`main.c` 还保留了窗口级调试入口，便于查看 `model.c` 原始输出：

- `./build/bnn --window-random`
- `./build/bnn --window-txt input.txt`
- `./build/bnn --window-bin input_int16le.bin`

这些模式直接调用：

- `model_init()`
- `model_process_sample()`

不经过 `decision.c`

输出列：

- `sample_idx`
- `kept`
- `logit0`
- `logit1`
- `pred`

## 5. 后续集成到其他工程时该怎么用

如果你是后续开发者，通常不需要把 `main.c` 也搬过去。

真正需要集成的是：

- `c/include/model.h`
- `c/include/decision.h`
- `c/src/model.c`
- `c/src/decision.c`
- `c/generated/model_weights.c`

推荐集成方式：

1. 在你的工程里保留一个长期存在的 `DecisionCtx`
2. 系统每采到一个新样本，就调用一次：

```c
decision_process_sample(&ctx, sample, logits, &pred, &valid_windows);
```

3. 当它返回 `true` 时，说明已经得到一个段级分类结果
4. 使用 `pred` 作为这一段时间的最终分类

一个最小伪代码如下：

```c
DecisionCtx ctx;
int32_t logits[2];
int pred;
uint16_t valid_windows;

decision_init(&ctx);

for (;;) {
    int16_t sample = get_next_audio_sample();
    if (decision_process_sample(&ctx, sample, logits, &pred, &valid_windows)) {
        if (pred >= 0) {
            handle_segment_prediction(pred, logits, valid_windows);
        }
    }
}
```

如果你的上层业务不想用固定 `10.24s` 决策，而是想自己做策略，那么可以跳过 `decision.c`，直接使用：

- `model_init()`
- `model_process_sample()`

也就是把 `model.c` 当成“窗口级 logits 发生器”来用。

## 6. Python 侧只需要知道什么

Python 代码主要用于：

- 训练模型
- 导出权重
- 评估 Python/C 一致性

主文件：

- 训练：`python/train/main_bnn_streaming.py`
- 导出：`python/export/gen_model.py`
- 评估：`python/tools/eval_float_vs_c_parallel.py`

但如果你只是做 C 侧集成，真正需要关心的还是上面那几个 C 文件。

## 7. 当前默认产物

默认部署权重：

- `checkpoints/deploy_streaming_segment.pt`

导出产物：

- `c/generated/model_weights.c`
- `c/generated/model_export_meta.json`

参考输出：

- 段级：
  - `c/generated/reference_output.txt`
  - `c/generated/reference_real_output.txt`
- 窗口级：
  - `c/generated/reference_window_output.txt`
  - `c/generated/reference_real_window_output.txt`

如果只是做集成，优先关注：

- `model.c`
- `decision.c`
- `model_weights.c`

## 8. 资源占用估算

以下数字来自当前仓库中的实际 `sizeof` 和权重导出结果。

### 8.1 运行时 RAM

当前结构体大小：

- `sizeof(ModelCtx) = 3464 bytes`
- `sizeof(DecisionCtx) = 3480 bytes`

因此如果实际部署使用段级决策层，常驻运行时状态大约是：

- `3480 bytes`
- 约 `3.40 KB`

`DecisionCtx` 只比 `ModelCtx` 多出约 `16 bytes`，主要是：

- 段内累计样本数
- 段内累计 logits
- 段内有效窗口计数

### 8.2 权重常量区

`c/generated/model_weights.c` 中的数组总大小：

- `17448 bytes`
- 约 `17.0 KB`

分项如下：

- `L1_WEIGHTS`: `544 B`
- `L1_BIAS`: `128 B`
- `L2_WEIGHTS_PACKED`: `2304 B`
- `L2_MULT`: `256 B`
- `L2_BIAS`: `256 B`
- `L3_WEIGHTS_PACKED`: `5120 B`
- `L3_THRESHOLDS`: `256 B`
- `FC1_WEIGHTS`: `8192 B`
- `FC1_BIAS`: `256 B`
- `FC2_WEIGHTS`: `128 B`
- `FC2_BIAS`: `8 B`

另外还有少量标量常量：

- `L1_OUT_MULT`, `L1_OUT_SHIFT`
- `L2_OUT_SHIFT`
- `FC1_OUT_MULT`, `FC1_OUT_SHIFT`
- `FC2_OUT_MULT`, `FC2_OUT_SHIFT`

这些加起来只有很少几个字节，可以忽略不计。
