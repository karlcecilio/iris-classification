# 使用官方Python轻量级镜像
FROM python:3.9-slim

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 设置工作目录
WORKDIR /app

# 安装系统依赖（如果需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 复制应用程序代码
COPY src/ ./src/

# 创建数据目录（如果需要）
RUN mkdir -p /app/data

# 设置卷挂载点（可选）
VOLUME ["/app/data"]

# 设置容器启动时执行的命令
CMD ["python", "src/model.py"]

# 暴露端口（如果以后需要API服务）
# EXPOSE 5000

# 添加健康检查（可选）
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import sklearn; print('Health check passed')" || exit 1
