# API Key 替换指南

## 📍 当前位置

配置文件: `TEACHER_KB\config.py`
第 39 行: `API_KEY = "sk-your-api-key-here"`

## 🔑 获取真实 API Key

1. 访问：https://dashscope.console.aliyun.com/
2. 登录阿里云账号
3. 点击「API-KEY 管理」→「创建新的 API-KEY」
4. 复制生成的 key (格式类似：sk-xxxxxxxxxxxxxxxx)

## ⚙️ 替换方法

**方式一：直接编辑**
```python
# 打开 config.py，找到第 39 行
API_KEY = "sk-your-api-key-here"  # 原内容

# 改为 (把你的 key 填进去)
API_KEY = "sk-xxxxxxxxxxxxxxxxxxxx"  # 你的真实 key
```

**方式二：使用记事本**
1. 右键 `config.py` →「打开方式」→「记事本」
2. 查找: `sk-your-api-key-here`
3. 替换为: `sk-你的真实 key`
4. 保存

## 🔄 生效方式

修改后有两种生效方式:
1. **自动刷新**: Streamlit 会自动检测文件变化 (推荐)
2. **手动重启**: 关闭命令行窗口，重新启动

## ✅ 验证是否成功

在 Web 界面输入问题测试:
```
Q: 什么是师德？

[成功] 看到 AI 回答
[失败] 显示 "[错误] API 调用失败 (401)" → 检查 key 是否正确
```

---

如有问题随时问我！🚀
