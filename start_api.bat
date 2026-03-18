@echo off
chcp 65001 >nul
echo ============================================
echo   🎓 师德教育 RAG 评测系统 - API 模式启动
echo ============================================
echo.

REM 设置 UTF-8 编码
set PYTHONUTF8=1

REM 检查配置
if not exist "config.py" (
    echo ❌ 错误：找不到 config.py 文件
    pause
    exit /b 1
)

REM 提示用户确认 API Key
echo 请先确认已完成以下配置:
echo   1. 在 config.py 中填入了 API_KEY
echo   2. 网络连接正常
echo.
set /p confirm="是否继续？(Y/N): "
if /i not "%confirm%"=="Y" (
    echo 已取消启动
    pause
    exit /b 0
)

echo.
echo 🚀 正在启动 Web 界面...
echo 浏览器将自动打开 http://localhost:8501
echo.

REM 启动 Streamlit
D:\jupyter\envs\teacher_agent\streamlit run app.py

pause
