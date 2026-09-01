# Multioperator-sgHMC

## 工作流程（本地开发 → GitHub → 服务器运行 → 拉取结果）

```bash
# 1. 本地修改代码后提交并推送
git add -A && git commit -m "your message"
git push

# 2. 服务器上拉取最新代码并运行
ssh myserver
cd ~/Multioperator-sgHMC
git pull
# 运行你的程序，例如：python3 main.py

# 3. 服务器运行结束，把结果提交并推送
git add -A && git commit -m "run results"
git push

# 4. 回到本地拉取结果
git pull
```

## 环境

- 本地：Windows + Git 2.54
- 服务器：fchpc (10.181.9.80)，用户 wutong，Python 3.10.12
- 远程：https://github.com/Tongwu791/Multioperator-sgHMC
