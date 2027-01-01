# matriz.sh LLAVES S0 S1 [COND]: recién nacida y después de cada otro
export MATRIZ=1; J="atrapar bajo carro montana acrobot"
for b in $J; do python ../../experiments/estorba/vidas.py $b $2 $3 $1 $4; for a in $J; do [ $a = $b ] || python ../../experiments/estorba/vidas.py "$a>$b" $2 $3 $1 $4; done; done
