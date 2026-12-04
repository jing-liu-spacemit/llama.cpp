# K3 上使用 llama.cpp 运行 MoE 模型

本指南介绍如何在 SpacemiT K3 板上编译本分支、登记专用 NVMe SSD、准备受支持的 GGUF 模型，并使用原生 llama 命令运行。

## 1. 编译

在 K3 Bianbu 板上安装构建工具和磁盘识别开发包：

```bash
sudo apt-get install build-essential cmake pkg-config python3 libblkid-dev
```

还需要已安装的 SpacemiT 运行库，以及相互匹配的 SPDK/DPDK 头文件、pkg-config 文件和静态库。以下按 SpacemiT 运行库安装在 `/usr`、SPDK pkg-config 文件安装在 `/usr/local/lib/pkgconfig` 编写；位置不同请相应调整。

```bash
export SPERT_DIR=/usr
export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion spdk_nvme spdk_env_dpdk spdk_syslibs blkid
```

在仓库根目录首次配置并编译：

```bash
cmake -B build \
    -DLLAMA_K3_SPDK=ON \
    -DGGML_SPACEMIT=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CPU_RISCV64_SPACEMIT=ON \
    -DGGML_CPU_REPACK=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DGGML_RVV=ON \
    -DGGML_RV_ZVFH=ON \
    -DGGML_RV_ZFH=ON \
    -DGGML_RV_ZICBOP=ON \
    -DGGML_RV_ZIHINTPAUSE=ON \
    -DGGML_RV_ZBA=ON \
    -DCMAKE_TOOLCHAIN_FILE=${PWD}/cmake/riscv64-spacemit-linux-gnu-gcc.cmake \
    -DCMAKE_INSTALL_PREFIX=build/installed

cmake --build build --parallel $(nproc) --config Release
```

新建的构建目录中 `GGML_BACKEND_DL` 默认关闭。确认程序已生成：

```bash
ls -l build/bin/llama-k3-prepare build/bin/llama-cli build/bin/llama-server build/bin/llama-bench
```

## 2. 登记专用 SSD

先确认目标盘不是系统盘，并选择整块 NVMe 的稳定 EUI 路径：

```bash
lsblk -o NAME,TYPE,SIZE,SERIAL,WWN,MOUNTPOINTS
ls -l /dev/disk/by-id/nvme-eui.*
SSD=/dev/disk/by-id/nvme-eui.<替换为目标盘的16位EUI>
```

首次登记时，专用且可信的 K3 主机可明确启用专用主机设置：

```bash
sudo ./build/bin/llama-k3-prepare --register-ssd --dedicated --target "$SSD"
```

普通专用盘不需要 `--dedicated`：

```bash
sudo ./build/bin/llama-k3-prepare --register-ssd --target "$SSD"
```

登记会创建或更新 `/etc/llama-k3/storage.json`，读取设备身份和容量，保留已有分配，不格式化、不清空或重写 SSD。`--dedicated` 会为独占可信主机登记 2192 个 2 MiB 大页，并在无 IOMMU 时授权运行期临时启用 VFIO 无隔离模式；DMA 可访问主机内存，绝不能用于共享主机或不可信设备。重复登记保留原有模型分配；换回原设备并重新登记时会恢复离线分配记录。

**保留 `/etc/llama-k3/storage.json`。** 删除它会丢失原模型区间的授权账本；SSD 上的数据不会自动重新登记。

## 3. 准备模型

当前准备工具支持本分支适配的 Qwen3-30B-A3B GGUF。设置 GGUF 路径并准备模型：

```bash
MODEL=/root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf
sudo ./build/bin/llama-k3-prepare -m "$MODEL" --target "$SSD"
```

成功后会在原始 GGUF 旁生成 `${MODEL}.k3.json`。在同一块 SSD 上准备其他模型时，保持 `SSD` 不变，只更换 `MODEL`：

```bash
MODEL=/实际路径/第二个模型.gguf
sudo ./build/bin/llama-k3-prepare -m "$MODEL" --target "$SSD"
```

工具会避开账本中已有的分配。若新模型所选区间含未登记数据，默认停止；确认允许覆盖当前所选区间后，才加 `--force`。它不能用于 `--target auto`，也不能覆盖账本中已登记的模型区间：

```bash
sudo ./build/bin/llama-k3-prepare -m "$MODEL" --target "$SSD" --force
```

## 4. 运行模型

先检查 CLI 实际加载的 llama 库：

```bash
ldd ./build/bin/llama-cli | grep libllama.so
```

若显示的路径位于当前 `build/bin`，无需设置 `LD_LIBRARY_PATH`。若错误地加载了系统其他版本的 llama 库，在仓库根目录运行以下命令，再从同一终端启动 CLI、server 或 bench：

```bash
export LD_LIBRARY_PATH="$PWD/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

以下命令沿用 K3 AI 文档中的 CLI 参数，`MODEL` 使用已准备模型的原始 GGUF 路径：

```bash
MODEL=/root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf
./build/bin/llama-cli -m "$MODEL" -t 8 --no-mmap -c 15360
```

启动 server：

```bash
./build/bin/llama-server -m "$MODEL" -t 8 --host 127.0.0.1 --port 8080 \
    --ctx-size 15360 --n-gpu-layers 0 --batch-size 512 --metrics --no-mmap
```

运行基准：

```bash
./build/bin/llama-bench -m "$MODEL" -t 8 -lm none -fa 1 -p 64 -n 64
```
