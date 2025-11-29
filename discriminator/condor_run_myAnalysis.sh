#!/bin/bash

cd /home/home1/institut_3a/ckuo
source ~/.bashrc

mamba activate /net/software/miniforge3/envs/bhive

cd /home/home1/institut_3a/ckuo/b-hive/scripts/discriminator

python -u analysis_xgb.py