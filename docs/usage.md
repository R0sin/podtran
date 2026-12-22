# 任务与维护

[返回 README](../README.md) · [配置指南](configuration.md) · [常见问题](troubleshooting.md)

## 恢复任务

`podtran resume` 默认恢复最近一个任务，也可以指定任务 ID 或唯一前缀：

```powershell
podtran tasks
podtran status
podtran resume 20260415-083242-50ed61
```

上面的 ID 仅为示例，请换成 `podtran tasks` 列出的实际值。已完成且仍有效的阶段会跳过，翻译和 TTS 会继续使用兼容的部分结果。改变模型或其他影响输出的配置，可能使旧结果失效。

新运行 `podtran run AUDIO` 会创建新任务，并尝试复用共享缓存；要继续中途中断的进度，请使用 `resume`。

### 音频文件与缓存

创建任务时，podtran 会生成一份 FLAC 音频供后续处理使用。这份文件可能比原来的压缩音频更大。本地原文件会保留，之后修改原文件也不会改变已创建的任务。URL 下载的临时音频会在转换成功后删除；转换失败时会保留，已有处理文件也不会被覆盖。

使用 `--preview` 时，podtran 截取前 300 秒。如果同时开启去广告，会先删除广告片段，再截取预览。预览文件保存为 `preview.flac`，本地完整任务的处理文件保存为 `processing.flac`。

缓存根据实际处理的音频内容判断能否复用。只修改标题等标签不会影响缓存；裁剪音频、改变静音时长、采样率或声道后，可能需要重新处理。重新压缩的音频即使听起来相同，也不保证能复用缓存。

每次运行 URL 都会重新下载并创建新任务。如果处理后的音频内容和相关配置相同，仍可复用之前的结果。要继续已有任务，请使用 `podtran resume`。

如果恢复时提示任务使用旧版音频格式，请用原始音频或 URL 重新运行 `podtran run`。旧任务文件、缓存和成品会保留。

### 临时切换翻译服务

如果原翻译渠道无法处理剩余片段，可以只为本次恢复切换翻译 provider。已成功的片段会保留，新 provider 只处理失败或缺失的片段；model、endpoint 和密钥仍从当前配置读取：

```powershell
podtran resume 20260415-083242-50ed61 --translation-provider openai-compatible
```

## 后台运行与停止

```powershell
podtran run "podcast.mp3" --background
podtran status
podtran stop
podtran resume --background
```

`status`、`stop` 和 `resume` 省略任务 ID 时都选择最近任务，也支持指定 ID。`stop` 会验证后台进程归属，终止进程树并将任务标记为中断；前台任务使用 `Ctrl+C`。日志保存在任务目录的 `run.log` 中。

恢复时可以组合使用 `--background` 和 `--translation-provider`。

## 说话人数量

默认按 2–5 人进行说话人区分。已知人数时可缩小范围，例如单人播客：

```powershell
podtran run "podcast.mp3" --min_speakers 1 --max_speakers 1
```

## 自定义工作目录

`--workdir` 会一起移动配置、任务和共享缓存的位置。后续命令应使用同一个目录：

```powershell
podtran init --workdir "D:\podtran-data"
podtran run "podcast.mp3" --workdir "D:\podtran-data"
podtran resume --workdir "D:\podtran-data"
```

默认目录布局：

```text
~/.podtran/
  config.toml
  artifacts/
    tasks/<task_id>/
      transcript.json     # 转写
      segments.json       # 翻译前重建的分段
      translated.json     # 翻译与逐段进度
      voices.json         # 音色信息
      refs/               # 克隆参考音频
      tts/                # 逐段配音
      final/              # 合成暂存目录（完成后自动迁移至输出路径）
      manifests/          # 阶段状态
      run.log             # 运行日志
    cache/                # 跨任务共享缓存
```

## 单独运行一个阶段

以下 `TASK` 需替换为已有任务 ID 或唯一前缀。单阶段命令不会自动运行前置阶段。

| 命令 | 前提 |
| --- | --- |
| `podtran transcribe TASK` | 已有任务及其源音频 |
| `podtran translate TASK` | 已有 `transcript.json` |
| `podtran synthesize TASK` | 翻译已完成 |
| `podtran compose TASK` | 所需逐段配音已完成 |

例如，修改输出倍速后只需运行 `podtran compose TASK`。完整流程为 `transcribe → translate → synthesize → compose`。

## 升级与卸载

通过 uv 安装后，可使用 [uv 的工具升级命令](https://docs.astral.sh/uv/concepts/tools/#upgrading-tools)：

```powershell
uv tool upgrade podtran
```

如需重建安装环境，在 [README 中对应的安装命令](../README.md#安装)加上 `--force`。例如本地 TTS 版本：

```powershell
uv tool install --force --python 3.11 --torch-backend auto "podtran[qwen-local] @ git+https://github.com/R0sin/podtran"
```

卸载 CLI：

```powershell
uv tool uninstall podtran
```

## 清理缓存

`podtran cache clean` 清理共享缓存；按时间筛选等参数见 `podtran cache clean --help`。

## 从源码开发

```powershell
git clone https://github.com/R0sin/podtran
cd podtran
uv sync
uv run podtran --help
uv run ruff check src tests
uv run pytest -q
```

实际运行本地 Qwen TTS 时，改用 `uv sync --extra qwen-local` 安装可选依赖。测试使用模拟的外部服务，无需下载或运行真实模型。
