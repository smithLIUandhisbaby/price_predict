# 部署说明

**重要提示**: 在服务器上运行 Python 时，必须使用 Docker 容器 `price-arithmetic-541`，而不是系统 Python。

```bash
# 快速命令参考
docker exec -it price-arithmetic-541 bash                                          # 进入容器
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python scripts/cleanup_model.py --model-id 999999"  # 运行脚本
```

## 测试服务器配置

> **待办（网络不可达）**: 当前网络环境无法连通 10.50.135.210，以下远程步骤待网络恢复后执行；服务器在推送新代码前保持旧布局不受影响。推送时需同步 `config/provinces/` 目录，并按新格式重写服务器上的 `config.ini`（删除 `config/database_config.ini`、`config/script_config.ini`）。

**Docker 容器状态**: price-arithmetic-541 运行中

- **服务器**: 10.50.135.210
- **用户名**: root
- **密码**: xianyi@2020
- **服务器路径**: /data/dev/python_jituan/zj/price_forecasting_AI
- **容器路径**: /home/docker/python/psts-zj-es/price_forecasting_AI

**路径映射**:
| 位置 | 路径 |
|------|------|
| 本地 Windows | D:\CODE\python\datang\ZHEJIANG\price_predict |
| 服务器 | /data/dev/python_jituan/zj/price_forecasting_AI |
| Docker 容器 | /home/docker/python/psts-zj-es/price_forecasting_AI |

## 部署方法

### 方法 1: 使用 rsync (推荐)

```bash
# 同步整个项目（排除不需要的文件）
rsync -avz --progress \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude "model/*.pkl" \
  --exclude "log" \
  --exclude "config.ini" \
  --exclude "*.pyc" \
  . root@10.50.135.210:/data/dev/python_jituan/zj/price_forecasting_AI/
```

### 方法 2: 使用 scp

```bash
# 同步源代码和脚本
scp -r src scripts config root@10.50.135.210:/data/dev/python_jituan/zj/price_forecasting_AI/
```

### 方法 3: 使用 PowerShell 脚本

```powershell
# 在 Windows 上运行
.\tools\deploy_test.ps1
```

### 方法 4: 使用批处理脚本

```cmd
# 在 Windows 上运行
tools\deploy_test.bat
```

## SSH 连接测试

```bash
# 测试 SSH 连接
python tools/ssh_test.py

# 执行远程命令
python tools/ssh_test.py --command "ls -la"
```

## 注意事项

1. **密码管理**: 建议配置 SSH 密钥认证，避免每次输入密码
2. **文件排除**: 部署时排除了 `.git`、`__pycache__`、模型文件、日志等
3. **配置文件**: `config.ini` 包含数据库凭据，不入库不外发；服务器上按 `config.ini.example` 模板单独配置
4. **模型文件**: 模型文件较大，建议在服务器上重新训练或单独同步
5. **路径差异**: 服务器路径和容器路径不同，注意区分

## 服务器端操作

**重要**: 在服务器上运行 Python 时，需要从 Docker 容器 `price-arithmetic-541` 中调用 Python，而不是直接使用系统 Python。

**容器路径**: `/home/docker/python/psts-zj-es/price_forecasting_AI`

### 1. 进入 Docker 容器

```bash
# 进入 price-arithmetic-541 容器
docker exec -it price-arithmetic-541 bash

# 或者在容器内执行命令
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python scripts/cleanup_model.py --model-id 999999"
```

### 2. 安装依赖

```bash
# 在容器内执行
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && pip install psycopg2-binary pandas numpy scikit-learn lightgbm joblib cryptography"
```

### 3. 配置数据库

按 `config.ini.example` 模板编辑 `config.ini`，在 `[database]` 段配置数据库连接信息。

### 4. 运行测试

```bash
# 在容器内执行测试
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python -m pytest tests/ -v"
```

### 5. 测试删除功能

```bash
# 创建测试模型文件
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python -c \"import joblib; joblib.dump({'test': True}, 'model/999999_1.pkl')\""

# 运行删除脚本
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python scripts/cleanup_model.py --model-id 999999"

# 测试 dry-run 模式
docker exec price-arithmetic-541 bash -c "cd /home/docker/python/psts-zj-es/price_forecasting_AI && python scripts/cleanup_model.py --model-id 999999 --dry-run"
```