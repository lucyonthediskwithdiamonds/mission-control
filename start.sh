#!/bin/bash
# Start Mission Control dashboard on 127.0.0.1:5050

cd ~/mission-control
export PYTHONUNBUFFERED=1
/usr/bin/python3 server.py
