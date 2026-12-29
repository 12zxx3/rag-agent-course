# -*- coding: utf-8 -*-
"""期末科研智能体启动入口： python run_robotics.py  ,  访问 http://127.0.0.1:8001"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("apps.robotics_server:app", host="127.0.0.1", port=8001, reload=False)
