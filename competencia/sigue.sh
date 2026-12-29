until grep -q LISTO /tmp/rec/mc.log; do sleep 20; done
kill -CONT 17989
