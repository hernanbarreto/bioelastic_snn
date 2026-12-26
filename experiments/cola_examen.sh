#!/bin/bash
# Recalcula la caché del examen para el default que duerme (0.3.0), detrás de las otras líneas: espera a que no quede ninguna cola
# de los desafíos ni la medición del silencio, y antes de cada mundo vuelve a mirar. Retoma desde su caché.
# Uso: setsid nohup bash experiments/cola_examen.sh >> results/examen/cola.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9> /tmp/cola_examen.lock
flock -n 9 || { echo "ya hay una cola"; exit 1; }
RAMA=$(git branch --show-current)
guardar() { git add results/examen && git commit -qm "Examen: caché del default que duerme (0.3.0)" -- results/examen > /dev/null; git push -q origin "$RAMA"; }
# turno: ninguna otra cola ni medición en 5 miradas seguidas, una por minuto
turno() { n=0; while [ $n -lt 5 ]; do
    if pgrep -f 'cola_desafios\.sh|exp_desafios\.py|medir_silencio\.py|cola_progreso\.sh|cola_version\.sh' > /dev/null; then n=0; else n=$((n + 1)); fi
    sleep 60; done; }
D='{"nombre": "default", "cerebro": {}}'
for m in w4 carro montana externo; do turno; echo "== $(date -u +%FT%TZ) $m"; nice python3 experiments/examen.py correr "$D" --mundos $m; guardar; done
# Pong y Breakout con 20 semillas, como tenía el default anterior
for m in pong breakout; do turno; echo "== $(date -u +%FT%TZ) $m"; nice python3 experiments/examen.py correr "$D" --mundos $m --semillas 20; guardar; done
echo "== fin"
