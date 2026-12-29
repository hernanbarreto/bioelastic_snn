cd /home/claude/wt/videos060
while pgrep -f "cola_premio.sh" >/dev/null; do sleep 20; done
nice -n 15 python3 /home/claude/control/sorteo_breakout.py > /home/claude/wt/videos060/results/sorteo_breakout.log 2>&1
nice -n 15 python3 experiments/diag_credito.py correr w4 "base,premio 0.03 0" 340000 342000
