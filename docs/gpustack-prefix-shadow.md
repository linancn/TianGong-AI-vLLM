# GPUStack 前缀亲和性影子验证

[影子插件](../deploy/gpustack/prefix-shadow/main.go)在隔离的 GPUStack 2.3.1 Envoy 中运行。只统计同一条合成请求的前缀建议与网关决定是否一致。没有生产安装步骤、路由写入开关或启动服务。生产控制面、鉴权和推理容器保持原状。

## 离线检查与回放

从仓库根目录执行。需要 Go 1.24.4 或更新版本、Python 3、Docker 和本机已有的 [GPUStack 固定镜像](../deploy/gpustack/release.json)。首次准备工具链和 Go 模块可联网，模块已缓存后可全程离线。Go 模块使用 GPUStack Higress 插件包 v0.5.1.post2 的 [wire 协议](https://github.com/gpustack/gpustack-higress-plugin/blob/v0.5.1.post2/extensions/gpustack-lb/wire/wire.go)，与生产 Python 环境分离。

```bash
(cd deploy/gpustack/prefix-shadow && GOWORK=off go mod download)
export GOPROXY=off
bash deploy/gpustack/prefix-shadow/run.sh --check
```

`--check` 校验模块、执行 go vet 和单元测试、编译 `output/prefix-shadow/shadow.wasm`。有 C 编译器时可另执行 `(cd deploy/gpustack/prefix-shadow && go test -race ./...)`。

回放输入为本地忽略的 `output/prefix-shadow/loads.json`，每行代表一次选择时五个实例的并发数，整个文件是一个二维 JSON 数组。只接受 1–1000 组非负整数，每个值不超过 1000。使用已有 Prometheus 数据时，固定部署顺序，取同一采样时刻的五组 `gpustack:num_requests_running`。跳过任一实例缺测或陈旧的时刻。引擎运行数是网关在途量的近似值，不含请求正文、身份、路径或真实会话关系。没有快照时可生成纯合成输入，以下命令不会覆盖已有文件。

```bash
python3 - <<'PY'
import json
from pathlib import Path
p = Path("output/prefix-shadow/loads.json")
if not p.exists():
    with p.open("x") as f:
        json.dump([[8 + ((i + j) % 5) for j in range(5)] for i in range(240)], f)
PY
bash deploy/gpustack/prefix-shadow/run.sh --replay
```

回放在断网、只读、限制 CPU 和内存的临时容器内执行。仅挂载两个 Wasm 文件、数字快照和回放脚本，所有 HTTP 请求指向容器自己的回环接口。容器关闭时清理临时配置和索引。不要将真实请求、凭据或数据库导出用作输入。

## 如何判断结果

- 基线组和影子组都加载原生候选发布器、会话亲和性（权重 1）、最少在途请求（权重 1.5）和最终分流器。测试专用的 `replay-only.wasm` 在评分前向五个 mock 候选写入同一批负载数，禁止将此测试模块部署到真实网关。模拟后端验证实际选中的目标、模型重写、消息内容、会话头、HTTP 状态和 SSE 内容。
- 仅影子组在最终选择之后读取候选和选中集群。校验时无会话头请求必须落到最低负载集合，有唯一最小值或固定会话的样本在两组中必须一致。并列时原生分流器会随机选择，计数可能随运行变化。
- 固定用例覆盖 Chat、Responses、模型代理 Responses、Messages、工具结果、分块、SSE、单目标过载、超长正文、失败响应和显式会话。随后 12 个合成任务交错续写，每个数值样本对应一个请求。末行 PASS 表示断言全部通过。回环耗时包含模拟服务和网关，不能当作模型 TTFT。
- `trace only` 单独统计负载快照阶段。指标前缀为 `tg_prefix_shadow_`。cold 表示没有可用历史，shared 为相同前缀已分布到至少三个实例，spill 为负载保护放弃推荐，agree 和 disagree 比较建议与实际分流。disagree 不代表实际缓存未命中或可节省的算力。learned 统计完整 HTTP 200 后记录的实际目标，failed 统计未完成或非 200。其余计数记录跳过原因。

## 匹配规则与边界

在 VM 内随机生成密钥，用 HMAC-SHA256 隔离路由、鉴权后消费方、逻辑模型和协议。消费方仅用于隔离，不能单独决定副本。按消息顺序对紧凑 JSON 计算累积指纹，计入工具定义、输出格式和思考等影响前缀的参数。仅在用户或工具文本累计至少 2048 字节的完整消息边界匹配。最多倒查最近 16 个合格边界，优先最长历史。更早的前缀可能漏配，这个限制只约束查询次数，仍要读取整个请求。系统消息不能单独触发匹配。不同 JSON 字段顺序或编码可能造成保守漏配。索引仅保留指纹、候选标识和过期时间，10 分钟过期。

已有 session-id 的请求交给原生策略。图片、无法识别的内容、仅有历史引用、超过 4096 项或 4 MiB 的请求均跳过。同一 VM 暂存请求的正文长度合计限 12 MiB，不含解析和分配开销。插件不暂停转发，不写分数或集群头，不调用外部服务，不读取回复正文。仅在流结束时学习真实选中的候选，HTTP 200 内嵌的业务错误无法辨别。

对无显式会话的请求，若前缀目标处于恢复惩罚期、达到并发上限、在途数达到 14 或比最低值多至少 3，则放弃该目标。否则近似比较前缀加分 0.2 与原生负载分差。允许多个候选持有同一前缀。上述参数仅用于实验。

## 跨线程共享与长请求压测

在同一工具链和镜像上执行 `GOPROXY=off bash deploy/gpustack/prefix-shadow/run.sh --stress`。独立断网容器上限为 3 个 CPU、3 GiB 内存。只挂载两个测试脚本和影子模块，无需负载文件，不加载回放注入模块。五个模拟后端、客户端和 Envoy 共用容器配额。压测程序依次启动三个全新的四线程 Envoy，比较原生分流（baseline）、每线程独立索引（local）和进程内共享索引（shared）。这里的 worker 指 Envoy 工作线程，与模型运行主机无关。

默认仍使用每线程独立索引，每线程最多 8192 条。实验配置 `shared=true` 使用同一 Envoy 进程、相同 Wasm VM ID 下的 Proxy-Wasm Shared Data。所有 VM 在接收请求前初始化共享的随机密钥和 1024 个固定桶，每桶最多 8 条记录。满桶移除最早写入的记录，记录可能提前淘汰。失效记录读取时忽略，写入时清理。并发写入按版本比较并交换，最多尝试 8 次。版本冲突累计在 `cas_retry`。读取异常或写入失败累计在 `index_error`，不改变请求。计数器 `shared` 仍指同一前缀在多个副本出现。共享范围不跨进程，也不承诺热重载或重启后保留历史。

先根据每个 worker 的连接接收计数，将 HTTP/1.1 长连接均摊并固定到四个线程。测试覆盖 12 个有方向的跨线程组合，同一个任务先由源线程发起，再交给目标线程续写。断言 local 组找回 0 次，shared 组找回 12 次，另以相同内容和不同消费方检查隔离。若连接发生替换则中止测试。

计时结束后，另外用 32 个约 1 MiB 的独立任务做四轮并发续写。每轮结束后所有任务轮换到下一个线程，确保每个线程只见到每个任务一次。检查 96 次续轮中查到前缀的次数，已匹配但因负载过高而放弃建议的 spill 也算找回。此项与连接固定的计时结果分开统计。

每条连接以 512 项合成历史预热，再逐轮续写。普通 Chat 和代理 Responses SSE 各占一半。请求约 256 KiB、1 MiB 和 3.75 MiB，均测 8 与 32 并发，1 MiB 加测 64 并发。每档 192 个计时请求。按字节构造正文，不使用模型分词器。校验重写后的模型、请求长度、尾部、响应状态和内容。检查影子计数时将被保护策略拒绝的建议单独计入 spill。单线程串行回归继续用 `--replay`。

每行 JSON 的 p50 和 p95 是端到端回环毫秒数，rps 是完成请求数除以整档时间，cpu_ms 是 Envoy 进程平均每请求 CPU 毫秒数，rss_mib 为每 20 毫秒采样的 Envoy 常驻内存最大值，可能含前一档积累的内存。三组都以模拟后端立即返回，不能推算模型吞吐、TTFT 或真实 KV 命中率。指纹反映历史落点，无法证明 KV 仍驻留。候选替换后旧标识不再匹配，同标识重启需等待过期。进入真实流量或主动分流前需另行评审。
