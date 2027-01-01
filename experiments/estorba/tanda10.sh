cd /home/claude/revisa; K=novV+marV+concV
for k in 0 $K $K+ya $K+ya+map; do python nuc2.py familia_espejo_vuelven 380000 380030 $k cu_ZLd; done
timeout 800 sh matriz2.sh $K 458100 458112 cu_ZLd
