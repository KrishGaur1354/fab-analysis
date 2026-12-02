#!/bin/bash
# usage: ./fault_run.sh <name> <load|drift|fan>   (drift/fan need `sudo -v` first, in this same terminal)
name=$1; mode=$2; cd ~/tsmc || exit 1
J=${JPOWER:-jpower}; T=/usr/src/tensorrt/bin/trtexec
E="--loadEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64"
gov=/sys/devices/system/cpu/cpufreq/policy0/scaling_governor; pwm=/sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
og=$(cat $gov); op=$(cat $pwm)
$J -i 10 -o $name.csv -- $T $E --duration=180 > $name.log 2>&1 &
jp=$!; sleep 90
python3 -c "import time;print(time.monotonic())" > $name.fault_t
case $mode in
  load)  $T $E --duration=85 > $name.load.log 2>&1 & ;;
  drift) echo performance | sudo -n tee $gov > /dev/null ;;
  fan)   echo 0 | sudo -n tee $pwm > /dev/null ;;
esac
wait $jp
[ $mode = drift ] && echo $og | sudo -n tee $gov > /dev/null
[ $mode = fan ] && echo $op | sudo -n tee $pwm > /dev/null
echo "$name done, fault_t_mono=$(cat $name.fault_t)"
