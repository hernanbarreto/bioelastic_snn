cd /home/claude/wt/videos060
D="nice -n 10 python3 experiments/diag_credito.py correr"; B="base,premio 0.03 0"
$D w4 "$B" 153000 154000
$D breakout "$B" 153000 153060
$D secuencia,familia_muda,buscar "$B" 153000 153200
$D calle,familia,familia_espejo,pong_sube,acrobot,montana,carro,atrapar "$B" 153000 153100
