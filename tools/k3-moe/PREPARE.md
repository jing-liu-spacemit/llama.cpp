# llama-k3-prepare (Linux, IME2)

构建目标为 `llama-k3-prepare`。首次打包还需要同目录下基于 `repack.cpp` 构建的 `k3-repack`（SpacemiT 静态链接后端配置，即 `GGML_BACKEND_DL=OFF`；系统加载器必须能找到依赖库）。使用已安装的、由 root 管理的程序、模型和目录，不要以 root 从可写的开发树运行。

### 登记 SSD

- 首次登记：`llama-k3-prepare --register-ssd --target /dev/disk/by-id/nvme-eui.<16位标识>`
- 独占可信的 K3 主机：显式加 `--dedicated`，登记 2192 个 2 MiB 大页；没有 IOMMU 隔离时授权运行期临时启用 VFIO 无隔离模式。DMA 可访问主机内存，禁止用于共享主机或不可信设备。
- 登记读取设备身份、容量，保留已有分配，不格式化或写模型数据。重复登记是幂等的；同一 PCI 插槽更换设备时，旧设备分配转入 `offline_devices`，重新插回原设备并登记可恢复。
- 保留 `/etc/llama-k3/storage.json`，它保存设备授权和模型区间；删除会丢失现有分配账本。

### 准备模型

- 新装：`llama-k3-prepare -m /srv/models/model.gguf --target auto`
- 旧装：`llama-k3-prepare -m /srv/models/model.gguf --target auto --adopt`。此模式即使验证失败也没有写 SSD 的路径。

`--target` 也可以从策略中按 EUI、BDF、序列号或设备节点筛选。它不能授权设备、指定偏移、创建策略或替代实测身份。`/etc/llama-k3/storage.json` 必须由 root 管理、仅 root 可读写；祖先目录不能是符号链接或允许非 root 写入。`start`（含）、`end`（不含）均为字节偏移。`lock` 必须是运行时实际使用的已有设备锁，绝不能新建替代锁。模型及旧材料必须是 root 所有、非组/其他用户可写的普通文件。所有策略写入者必须在更新前排他锁定 `/etc/llama-k3` 的目录 inode；设备使用者还必须遵守同一设备锁。

**旧装采用：只核对小文件，不重排、不全量哈希、不安装。** 指定 `--adopt`，或者所选设备配置了 `legacy_dir` 时，证据不足即停止；不会回退到新装。工具只读模型魔数和 stat、原始校验表、安装戳和完整索引；复核现场设备标识、签名及占用情况，不读取镜像区间来计算摘要。

- `legacy_dir` 是设备策略项中的绝对路径。保留原 `resident.image`、`checksums.sha256`、`index.tsv`，不可从当前盘或候选 GGUF 倒填。安装戳记录的是 **expert.bin** 的 inode、长度、mtime、ctime，随后是 BDF、偏移和长度，并非 GGUF 的 stat。索引摘要和逐行覆盖检查证明布局一致；打包源码里的 GGUF 路径、`PACK_OK`、相同文件名、大小、时间或抽样都不是历史模型的内容证明。
- 首次采用需要管理员单独授权的 `legacy_enrollment` 对象，位于对应设备的 root 策略项中。`basis` 为 `installation-record`（有可审计的原始证据）或 `admin-attestation`（明确接受无法追溯部分的风险）。其余必填字段：`model_sha256` 及与该摘要绑定的 `model_dev/model_ino/model_ctime_ns/model_size/model_mtime_ns`，`image_sha256`（当年 expert.bin 的摘要）、`index_sha256`、`stamp_sha256`（原戳全部字节，包括原有换行），以及 `serial/eui/bdf/offset/bytes`。长度、偏移和 stat 均为 JSON 整数；摘要为 64 位小写十六进制。若原校验表确有源 GGUF 摘要，设置 `legacy_model_checksum_entry` 以同时交叉检查该条目。
- 管理员须能说明两条关联：**该 GGUF 对象及其已知摘要 → 当时打包输出**；**该输出 → 特定命名空间、区间，且此后受排他管理**。保留原始打包输入记录、安装完成/回读记录与管理依据。如没有完整历史记录，只能经明确授权按 `admin-attestation` 登记，不能把推断写成历史事实。当前 stat 不是摘要；没有可信 GGUF 摘要或不能接受区间保管假设时，不登记。工具不生成 enrollment，不支持 CLI 跳过检查；成功后一并记录 `legacy_basis`。这些检查不证明介质今天逐字节未变。

**新装和恢复。** 只在经管理员确认可用的专用命名空间内选取第一个足够大的连续空档；任何 pending 或 ready 项都占空间。候选区间非全零即拒绝，不清空也不跳过异常数据。写盘前对 pending 策略记录执行文件 fsync、原子替换和目录 fsync。写后刷盘、丢弃块缓存并完整读回校验，通过后才发布 ready。异常退出可留下 pending；不可自动回收。缺失 sidecar 可由 ready 记录重新发布。

`model.gguf.k3.json` 遵循 v1 协议，层偏移均相对镜像起点。仅在可信 allocation 中额外保存 `model_dev`、`model_ino`、`model_ctime_ns`、`model_size`、`model_mtime_ns`、`image_sha256` 及 `layers`。复用时这五个 stat 字段一致才跳过 GGUF 全量哈希；若不同，旧装采用停止或要求匹配独立登记，不为旧装全量重算。新装模式可计算模型 SHA-256。普通推理不调用准备工具，不扫描整幅镜像。设备更换、失去排他控制或疑似介质损坏时，应离线重新核验，不能凭缓存证明盘内容未变。

无设备测试：`python3 tools/k3-moe/test_prepare.py -v`。测试使用临时普通文件，不提供可由环境变量或 CLI 打开的生产 fixture 模式。
明确授权覆盖时，设备策略中的一次性 `replace_once` 须含实际选中的 `serial`、`offset` 和 `bytes`，随 pending 记录一起消耗；已登记的分配不能被覆盖。
