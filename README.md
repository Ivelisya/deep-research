# Deep Research Autoresearch

这个项目把 `autoresearch` 的核心机制迁移到了一个联网的 deep research chat 上：

- 固定评测集
- 固定可编辑对象 `program.md`
- 每轮只修改策略文件
- 跑 benchmark 打分
- 更好就保留 commit
- 更差就 `git reset --hard` 回到上一个好版本
- 可选自动 `git push`

这不是“训练 Kimi 权重”的系统，而是“让 Kimi 自己迭代 research 策略”的系统。

## 项目结构

- `program.md`：唯一会被实验循环修改的策略文件
- `benchmarks/default.jsonl`：固定 benchmark 集
- `src/deepresearch/runtime.py`：单次 deep research chat 运行时
- `src/deepresearch/benchmark.py`：benchmark 评测与打分
- `src/deepresearch/loop.py`：autoresearch 风格的 keep/discard 循环
- `src/deepresearch/git_ops.py`：git 初始化、commit、restore、push
- `results.tsv`：实验结果记录，默认不纳入 git

## 运行模式

### 1. 正常聊天

```cmd
python -m src.deepresearch.cli chat "请联网调研 AI coding agent 的最新趋势"
```

如果你需要覆盖默认接口地址或模型，也可以这样运行：

```cmd
python -m src.deepresearch.cli chat "请联网调研 AI coding agent 的最新趋势" --base-url https://api.moonshot.cn/v1 --model kimi-k2.5
```

这会：

1. 读取 `program.md`
2. 先生成 research brief
3. 再调用 Kimi 的 `$web_search`
4. 输出最终回答
5. 保存会话到 `sessions/`
6. 保存 artifacts 到 `artifacts/`

### 2. 跑 benchmark

```cmd
python -m src.deepresearch.cli benchmark
```

这会用固定 benchmark 集对当前 `program.md` 打分。

### 3. 初始化 autoresearch 分支

如果当前目录还不是 git 仓库：

```cmd
python -m src.deepresearch.cli setup --tag apr10 --remote-url https://github.com/Ivelisya/deep-research.git
```

它会：

- 初始化 git
- 创建 baseline commit
- 把当前主分支规范成 `main`
- 可选添加 `origin`
- 创建 `autoresearch/apr10` 分支
- 初始化 `results.tsv`

### 4. 自动迭代

跑固定轮数：

```cmd
python -m src.deepresearch.cli iterate --rounds 3
```

持续运行直到你手动停止：

```cmd
python -m src.deepresearch.cli iterate --forever
```

如果你想在每次分数变好时自动推送：

```cmd
python -m src.deepresearch.cli iterate --forever --push-on-keep
```

## keep / discard 逻辑

每轮循环会执行：

1. 读取当前 `program.md`
2. 让 Kimi 根据上一轮 benchmark 结果提出一个单点改动
3. 改写 `program.md`
4. git commit
5. 跑 benchmark
6. 如果分数更高：保留 commit
7. 如果分数没有提升：写入 `results.tsv`，然后 `git reset --hard` 回退

这部分就是对 `autoresearch` 方案最直接的复刻，只是把 `train.py` 换成了 `program.md`。

## restore 和 push

恢复到最近一次 keep 的 commit：

```cmd
python -m src.deepresearch.cli restore
```

恢复到指定 commit：

```cmd
python -m src.deepresearch.cli restore --commit abc1234
```

手动推送当前分支：

```cmd
python -m src.deepresearch.cli push
```

## 环境变量

在项目根目录创建 `.env`：

```env
MOONSHOT_API_KEY=your-moonshot-open-platform-key
KIMI_MODEL=kimi-k2.5
KIMI_BASE_URL=https://api.moonshot.cn/v1
```

或者在 `cmd` 中临时设置：

```cmd
set MOONSHOT_API_KEY=your-moonshot-open-platform-key
```

## 排错

- 这个项目默认调用的是 Moonshot 开放平台接口：`https://api.moonshot.cn/v1`
- 如果你填的是 `sk-kimi-...` 这类 Kimi Code key，程序现在会在本地直接判定为不兼容，不再先撞到 401/403 再报错
- 可以先运行 `python -m src.deepresearch.cli status` 查看当前解析到的 `model`、`base_url`、`api_key_kind` 和 `config_compatibility`
- 如果你看到 “only available for Coding Agents”，说明当前 key 即使切到 `https://api.kimi.com/coding/v1`，也仍然只允许官方支持的 Coding Agent，不支持这个仓库这种直接 API 调用方式
- 这个仓库要正常运行联网 research，仍然需要 Moonshot 开放平台 key：<https://platform.kimi.com/console/api-keys>

## 注意

- `kimi-k2.5` 配合 `$web_search` 时，会关闭 thinking 模式
- `results.tsv`、`artifacts/`、`sessions/` 默认不进 git
- 自动回退会使用 `git reset --hard`，因此迭代前要求 tracked files 是干净的
