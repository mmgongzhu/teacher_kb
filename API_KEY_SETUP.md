# API Key 配置说明

## 📋 你需要做什么？

系统已切换到 **API 模式**，需要在 `config.py` 中填入你的 API Key。

---

## 🔑 获取 API Key（阿里云百炼）

### 步骤 1：注册/登录
访问：https://dashscope.console.aliyun.com/

### 步骤 2：实名认证
- 首次使用需完成实名认证
- 新用户通常有免费额度

### 步骤 3：获取 API Key
1. 进入「API-KEY 管理」页面
2. 点击「创建新的 API-KEY」
3. 复制生成的 key（格式类似：sk-xxxxxxxxxxxxxxxxxxxx）

### 步骤 4：开启服务
确保已开通「通义千问」服务

---

## ⚙️ 填入 API Key

打开文件 teacher_agent\config.py

找到第 35 行左右：
```python
API_KEY = "your-api-key-here"  # TODO: 替换为实际的 API Key
```

改为（把引号内的内容换成你的 key）：
```python
API_KEY = "sk-xxxxxxxxxxxxxxxxxxxx"  
```

保存文件即可。

---

## ✅ 验证配置

运行健康检查脚本：
```bash
teacher_agent\check_env.py
```

看到 `[PASS] API Key 配置    已配置` 即表示成功。

---

## 🆘 常见问题

### Q1: 找不到 API Key 页面？
A: 确保已登录阿里云账号，且访问的是 DashScope 控制台。

### Q2: 新用户没有免费额度吗？
A: 通常会赠送一定额度的免费调用，具体以官网为准。

### Q3: 可以切换回 Ollama 模式吗？
A: 当然可以！安装 Ollama 后，将 `config.py` 中的 `LLM_MODE = "api"` 改为 `"ollama"` 即可。

### Q4: 报错 "invalid API Key"
A: 
- 检查 key 是否复制完整（包括 sk- 前缀）
- 确保没有多余空格
- 确认账号已完成实名认证

---

如有问题随时告诉我！🚀
