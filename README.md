# K3 上使用 llama.cpp 运行 MoE 模型

本分支把 MoE 专家权重放到专用 NVMe 上，推理时按需读入 DDR 缓存。日常使用只有一条预处理命令，之后的 `llama-cli`、`llama-server`、`llama-bench` 与普通 llama.cpp 完全一致。

## 1. 编译

安装构建依赖和磁盘识别开发包：

```bash
sudo apt-get install build-essential cmake pkg-config python3 libblkid-dev
```

还需要 SpacemiT 运行库，以及匹配的 SPDK/DPDK 头文件、pkg-config 文件和静态库。以下按运行库在 `/usr`、SPDK pkg-config 在 `/usr/local/lib/pkgconfig` 编写：

```bash
export SPERT_DIR=/usr
export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion spdk_nvme spdk_env_dpdk spdk_syslibs blkid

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

cmake --build build --parallel $(nproc)
```

## 2. 登记专用 SSD（只需一次）

确认目标盘不是系统盘，取整块 NVMe 的稳定 EUI 路径：

```bash
lsblk -o NAME,TYPE,SIZE,SERIAL,WWN,MOUNTPOINTS
ls -l /dev/disk/by-id/nvme-eui.*
sudo ./build/bin/llama-k3-prepare --register-ssd --dedicated \
    --target /dev/disk/by-id/nvme-eui.<16位EUI>
```

独占可信的 K3 主机用 `--dedicated`；共享主机或不可信设备不要加。登记只读取设备身份和容量，不格式化、不清空 SSD，已有模型分配会保留。

**不要删除 `/etc/llama-k3/storage.json`**：它是模型区间授权账本，删掉后 SSD 上的数据不会自动重新登记。

## 3. 准备模型

一条命令即可，`--target` 可省略（默认使用已登记的专用盘）：

```bash
sudo ./build/bin/llama-k3-prepare -m /root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf
```

安装完成后，模型旁边会生成伴随清单 `模型.gguf.k3-tensor.json`。**推理时不需要任何环境变量或额外参数**，加载器会自动识别清单并启用 SSD 专家流式。

同一块 SSD 上再装其他模型，换 `MODEL` 重复上面的命令；工具会避开已有分配：

```bash
sudo ./build/bin/llama-k3-prepare -m /实际路径/第二个模型.gguf
```

- 已装过的同一模型直接复用，不重复写盘。
- `--rebuild` 强制重装到新的空档。
- 所选区间含未登记数据时默认停止。确认可覆盖后加 `--force`；只登记了一块盘时同样不需要 `--target`，登记了多块盘才需要显式指定，避免写错盘。

模型要求：单个 GGUF，含路由专家张量（`ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`，或 fused `ffn_gate_up_exps`），且这些张量的量化类型能被 SPACEMIT 后端重排。实测通过 Qwen3-30B-A3B（Q4_0）与 Qwen3.5-35B-A3B（Q4_0、Q4_K_M）。类型不支持时打包会直接报出具体张量名。

## 4. 运行模型

和普通 llama.cpp 一样，直接传原始 GGUF 路径：

```bash
./build/bin/llama-cli -m /root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf -t 8 -c 4096
```

```bash
./build/bin/llama-server -m /root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf -t 8 \
    --host 127.0.0.1 --port 8080 --ctx-size 4096 --batch-size 512 --metrics
```

```bash
./build/bin/llama-bench -m /root/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf \
    -t 8 -lm none -fa on -p 64 -n 64
```

无需 `LD_LIBRARY_PATH`：`build/bin` 下的程序使用同目录库。若确实加载到系统的其他版本，可临时 `export LD_LIBRARY_PATH="$PWD/build/bin:$LD_LIBRARY_PATH"`。

专家缓存读取统计打印在 stderr，例如 `k3 tensor-major SPDK: fills=... bytes=... read_ms=...`。

## 5. 参考性能

8 线程、Flash Attention 开启、`-lm none`、`pp64`/`tg64`，单位 token/s：

| 模型 | pp64 | tg64 |
|---|---:|---:|
| Qwen3-30B-A3B Q4_0 | 11.61 | 5.28 |
| Qwen3.5-35B-A3B Q4_0 | 9.84 | 4.02 |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | 9.13 | 3.91 |
