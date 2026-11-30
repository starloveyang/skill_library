#! /usr/bin/env python3
# -*- coding: utf-8 -*-
# GDK Connection Module

import agibot_gdk
import logging
import time

class ConnectGdk:

    def __init__(self):

        self.connect_flag = self.connect()

    # 初始化GDK系统
    def connect(self):

        if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
            logging.error("GDK initialization failed")
            return None
        logging.info("GDK initialized successfully")

        try:
            self.robot = agibot_gdk.Robot()
            time.sleep(2)  # 等待机器人初始化
            logging.info("Robot initialized successfully")
            return self.robot
        except Exception as e:
            logging.error(f"Robot initialization failed: {e}")
            return None

    # 释放GDK系统
    def close(self):

        if agibot_gdk.gdk_release() != agibot_gdk.GDKRes.kSuccess:
            logging.error("GDK release failed")
        else:
            logging.info("GDK released successfully")
