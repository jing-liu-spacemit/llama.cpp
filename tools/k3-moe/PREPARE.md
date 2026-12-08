# llama-k3-prepare (Linux, IME2)

构建目标为 `llama-k3-prepare`。首次打包还需要同目录下基于 `repack.cpp` 构建的 `k3-repack`（SpacemiT 静态链接后端配置，即 `GGML_BACKEND_DL=OFF`；系统加载器必须能找到依赖库）。使用已安装的、由 root 管理的程序、模型和目录，不要以 root 从可写的开发树运行。

### 登记 SSD

- 首次登记：`llama-k3-prepare --register-ssd --target /dev/disk/by-id/nvme-eui.<16位标识>`
- 独占可信的 K3 主机：显式加 `--dedicated`，登记 2192 个 2 MiB 大页；没有 IOMMU 隔离时授权运行期临时启用 VFIO 无隔离模式。DMA 可访问主机内存，禁止用于共享主机或不可信设备。
- 登记读取设备身份、容量，保留已有分配，不格式化或写模型数据。重复登记是幂等的；同一 PCI 插槽更换设备时，旧设备分配转入 `offline_devices`，重新插回原设备并登记可恢复。
- 保留 `/etc/llama-k3/storage.json`，它保存设备授权和模型区间；删除会丢失现有分配账本。

### 准备模型

`llama-k3-prepare -m /srv/models/model.gguf [--target auto]`

`--target` 省略时使用唯一登记的专用盘；也可以从策略中按 EUI、BDF、序列号或设备节点筛选。它不能授权设备、指定偏移、创建策略或替代实测身份。`/etc/llama-k3/storage.json` 必须由 root 管理、仅 root 可读写；只能由 root 写入。`start`（含）、`end`（不含）均为字节偏移。`lock` 必须是运行时实际使用的已有设备锁，绝不能新建替代锁。模型必须是 root 所有、非组/其他用户可写的普通文件。所有策略写入者必须在更新前排他锁定 `/etc/llama-k3` 的目录 inode；设备使用者还必须遵守同一设备锁。

**只有一种镜像布局。** `k3-repack` 从 GGUF 里找出实际的路由专家张量，逐个向后端查询该张量的每专家重排步长，按 `layer, role, offset, step, experts, type` 写入 `index.tsv`；`llama-k3-prepare` 把 `expert.bin` 原样写入 SSD，不做第二次重排。安装后生成的伴随清单是唯一的 `模型.gguf.k3-tensor.json`，`layout` 固定为 `spacemit-ime2-tensor-v1`。加载器和运行时只认这一个清单，不需要任何环境变量。

- 模型不设架构、层数、专家数或量化类型的门槛；后端无法重排某个张量时，打包直接报出该张量名和类型。
- 已装过的同一模型直接复用，不重复写盘；`--rebuild` 强制重装。
- 所选区间含未登记数据时默认停止；确认可覆盖才加 `--force`；只登记了一块盘时不需要 `--target`，登记了多块盘才需要显式指定，避免写错盘。

**写入与恢复。** 只在经管理员确认可用的专用命名空间内选取第一个足够大的连续空档；任何 pending 或 ready 项都占空间。候选区间非全零即拒绝，不清空也不跳过异常数据。写盘前对 pending 策略记录执行文件 fsync、原子替换和目录 fsync。写后刷盘、丢弃块缓存并完整读回校验，通过后才发布 ready。异常退出可留下 pending；不可自动回收。缺失 sidecar 可由 ready 记录重新发布。

`模型.gguf.k3-tensor.json` 遵循 v1 协议，层偏移均相对镜像起点。可信 allocation 中额外保存 `model_dev`、`model_ino`、`model_ctime_ns`、`model_size`、`model_mtime_ns`、`image_sha256` 及 `layers`。复用时这些 stat 字段一致才跳过 GGUF 全量哈希。普通推理不调用准备工具，不扫描整幅镜像。设备更换、失去排他控制或疑似介质损坏时，应离线重新核验，不能凭缓存证明盘内容未变。

无设备测试：`python3 tools/k3-moe/test_prepare.py -v`。测试使用临时普通文件，不提供可由环境变量或 CLI 打开的生产 fixture 模式。
明确授权覆盖时，设备策略中的一次性 `replace_once` 须含实际选中的 `serial`、`offset` 和 `bytes`，随 pending 记录一起消耗；已登记的分配不能被覆盖。
