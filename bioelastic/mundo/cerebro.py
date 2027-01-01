"""Cerebro del agente: una red en tasas que anticipa el próximo símbolo con la regla de ráfagas en
valor esperado (H3c), y una compuerta que decide cuándo aprender.

Es un `AprendizTresFactores` (la misma interfaz que el aprendiz mínimo: percibir, aprender, actuar,
actividad) con dos agregados que el agente usa si existen: `predice` (su predicción del próximo
símbolo reemplaza a la tabla del modelo del mundo) y `resultado` (llega el símbolo anticipado, la
necesidad del momento y la energía).

Sustrato (README 6.2, banco de conjunciones, ronda 3): tasas. Entrada: la corriente sensorial
(fuente, símbolo actual y anterior, recuerdo y contexto); ocultas 32 y 32; salida de 4 grupos. En cada
paso, `percibir` calcula la predicción con la observación de ahora; si la compuerta abre, `resultado`
aprende con la observación anterior y el símbolo que llegó:

    salida:  p = clip(pb + amp h g (y - e)),  d = (p - pb) e / amp       (pb 0.5; H3c)
    ocultas: p = clip(pb + amp h (Y d_arriba)), d = (p - pb) e / amp,   h = gain (1 - e)
    W_l <- W_l + eta d_l e_{l-1}^T,  con retroalimentación fija al azar Y

Plasticidad: "completa" (todas las capas), "reservorio" (sólo la salida; las ocultas quedan al azar)
o "congelada" (nada; tampoco las lecturas).

Compuerta (el evento que habilita la plasticidad ocurre con probabilidad N):
  siempre               N = 1 en cada paso con objetivo
  deficit               N = hambre(E): el déficit de energía presente, en [0, 1]
  azar                  N = p_azar, fija
  alostatica            N = max(hambre(E), hambre(E + tau b)): el déficit presente o el que traería
                        el balance propio de energía b (media móvil de dE por paso) en tau pasos
  alostatica_sorpresa   N = min(1, alostatica + kappa err): además, la necesidad de información,
                        que crece con el error de anticipación reciente err (media móvil de 1 - p del
                        símbolo que llegó)
  alostatica_informacion
                        N = max(alostatica, N_inf): la necesidad de información manda mientras hay
                        mucho por aprender. N_inf = 1 en modo «aprender»; en modo «consolidado»,
                        min(1, kappa err). Con err (rápida, tau_error) y err_l (lenta, tau_lento):
                        aprender -> consolidado si err < theta y |err - err_l| < delta (error bajo y
                        estable); consolidado -> aprender si err > theta + delta o si
                        err - err_l > delta (error inesperado). Nace en «aprender»
con hambre(E) = clip(2 (E_eq - E) / E_eq, 0, 1), la misma de senales.py. Con periodo_critico P > 0,
cualquier compuerta queda abierta del todo (N = 1) en los primeros P pasos de la vida: el período
crítico del desarrollo (Hensch 2005); después actúa sin cambios.

Por defecto (README 6.2, necesidad 6, y 6.12): plasticidad completa, período crítico de 4 000 pasos
(la crianza del diseño de la etapa 4) y después la compuerta alostatica_informacion (g3) con theta
0.7, delta 0.05, tau_lento 1000, tau 1000 y kappa 0.5. Con 272 semillas nuevas cumple los 4 criterios
de salida de la etapa 4 contra aprender siempre: la misma vida y la misma anticipación con 23 % menos
de energía de aprender. g2 y g3 sin período crítico anticiparon peor (necesidad 4 y 5). Desde la
prueba formal de 6.12, la salida aprende en el dominio log-odds (salida="logodds"): en W4, con 272
semillas nuevas, anticipa 0.187 más, vuelve a anticipar tras reglas nuevas en 609 pasos contra
1 061 y vive 7 592 pasos más que la misma red con la salida de H3c. Desde la prueba formal de 6.14, la
plasticidad usa la velocidad propia por modo (modos=0.3) con la tasa 0.3: en W4, con 272 semillas
nuevas, anticipa 0.952 contra 0.830 y vive 9 986 pasos más que el default anterior (salida en log-odds
con la tasa 0.1, sin modos). Desde la versión 0.3.0 duerme: el sueño de episodios, por necesidad y seguro (README 6.26;
SUENO_DEFECTO), que gana en los tres bancos y no daña W4 ni Pong. Desde la versión 0.4.0 la vuelta del error aprende (retro=0.0), la
red explora cuando nada de lo que pasa enseña (explorar, silencio y sustento) y la tasa es 0.1 (README 6.35 y 6.37). Desde la versión 0.5.0 es la red
entera (README 6.41; `resolver`): guarda lo que alcanza en ramas, suelta el hábito que pierde, ubica lo que ve por el efecto de sus actos si el cuerpo
dice cuáles se oponen, y repasa despierta en lugar de dormir. Con **DEFECTO_060 es el default 0.6.0, con **DEFECTO_050 el 0.5.0, y con **DEFECTO_040 el 0.4.0; **DEFECTO_030 el 0.3.0, y sumando sueno=None el 0.2.0, bit a bit. Es el cerebro por defecto del agente.

Proyección ortogonal hebbiana (etapa 5, segunda prueba; proyeccion.py): con proyeccion = tau > 0, cada
capa plástica tiene un circuito lateral que aprende con la regla hebbiana generalizada el subespacio de
su entrada; la plasticidad usa la traza presináptica proyectada fuera del subespacio consolidado. La
captura (consolidar las neuronas laterales nuevas hasta la fracción tau de la energía) la disparan la
transición de g3 a «aprender» y la novedad sensorial. Los spikes laterales y las sinapsis laterales
que cambian se cobran.

Salida (README 3.9 y 6.12): salida="logodds" (por defecto), d = t - e en la salida, o "h3c", la regla
de arriba (el default hasta la prueba formal de 6.12); las ocultas no cambian.

Velocidad propia por modo (README 6.14; modos.py): con modos = eps > 0, cada capa plástica tiene el
circuito lateral de la proyección, que estima los modos de su entrada con la regla de Sanger, y la
plasticidad usa la traza con los modos fuertes frenados. Los spikes y las sinapsis laterales se cobran.

Capa rala fija (README 6.20; rala.py): con rala = N > 0, la entrada sensorial pasa por una expansión
fija a N unidades con k = rala_activas activas (inhibición global) antes de las ocultas; las ocultas y
la plasticidad ven el código ralo. Los spikes de las unidades activas se cobran en cada propagación.

Repaso despierto (README 6.25; candidata, H1): con repaso = {"kappa", "largo"}, la red pide repasar
cuando lo que acaba de vivir la sorprende: el error de TD |delta| o el error de anticipación superan
kappa veces su media lenta (tau 1 000 pasos). Entonces se re-expone, en orden inverso (lo más reciente
primero, como el repaso invertido de las ondas agudas tras la recompensa: Foster y Wilson 2006), a las
últimas `largo` transiciones que guarda el mundo (memoria.MemoriaReciente, fuera del cerebro), con sus
propias reglas locales: el crítico y el actor con el error de TD de un paso recalculado con los pesos de
ahora, y las ocultas con la anticipación del símbolo que llegó, con la misma compuerta. Un período
refractario de `largo` pasos acota el repaso a una transición por paso. Cada transición repasada cuesta
como un paso de plasticidad: los spikes de la reactivación y cada sinapsis cambiada. No repasa dormida,
ni observa el mundo al repasar: el circuito lateral, el hipocampo del sueño y los detectores de g3 no
cambian.

Tercer factor en las ocultas (README 6.25; candidata, H2): con tercer_factor = eta_tf > 0, el error de
TD también modula la plasticidad de las ocultas, sumado a la anticipación. Cada sinapsis oculta lleva
una elegibilidad local, e <- gamma lambda e + psi pre, con psi = f'(e_post) (B_a (a - pi) + b_c): la
retroalimentación fija al azar desde el acto elegido y el crítico, como la retroalimentación del resto de
la red (alineamiento por feedback directo; la etiqueta de AuGMEnT, Rombouts et al. 2015, y las señales de
aprendizaje de e-prop con recompensa, Bellec et al. 2020). El cambio es eta_tf k e, con el mismo k =
ganancia delta / (1 + |phi|^2) del actor, cuando la compuerta de las ocultas abre (con su propio sorteo).
Las sinapsis cambiadas se cobran.

Consolidación en la sinapsis (candidata; dendritas/consolidacion.py): con consolidacion = {"variables",
"tau", "donde"}, cada peso del actor y del crítico, o de toda la red, es la variable rápida de una cadena
de variables cada vez más lentas (Benna y Fusi 2016). El flujo se integra en cada paso despierto y las
variables que cambian se cobran como sinapsis.

Modo de bajo consumo (candidata): con bajo_consumo = {"kappa", "tau"}, la necesidad de energía de g3, filtrada
con tau pasos, m en [0, 1], sube el umbral de todas las ocultas en kappa m, en la entrada de su sigmoide. La
deuda sostenida baja la actividad y el gasto, en percibir y en aprender; con la energía llena el umbral es el de
siempre. No toca la temperatura, el actor ni el crítico. Con "fijo", m es 1 siempre: el control que no mira la
energía.

Sueño (README 6.13, 6.18, 6.23 y 6.26; dendritas/repaso.py): el default tiene el hipocampo de episodios de
SUENO_DEFECTO; con otro sueno = {...}, el hipocampo generativo; con sueno=None, no duerme. Con "umbral" y "repasos_por_unidad", duerme por presión (6.18). Con "theta_on", duerme por
necesidad (6.23): cada n_sonda eventos de aprendizaje se sondea a sí mismo con muestras generadas, y
duerme si detecta el olvido de lo ausente (VigilanciaOlvido), con disparo de Schmitt y control de
realidad. Las sondas se cobran como aprender (spk_sonda); dormida, la traza de la velocidad por modo
no actualiza sus estadísticas y sus spikes laterales se cobran.
Con "hasta_ramas", solo mientras no haya ninguna rama guardada (ramas.py, en toda la red): el sueño cuida lo que comparten las
sinapsis, y desde la primera rama lo aprendido se conserva aparte. Donde las ramas no actúan, porque nada paga ni cuesta, duerme como siempre.
Con "goteo" (candidata), la misma alarma repasa sin dormir: unos episodios por paso mientras vive, con la reserva llena, hasta reparar.
En calma no hay alarma y no repasa. Con "cobra_hipocampo", el giro dentado y guardar episodios se pagan (README 6.38).

Energía (la cobra el mundo): spikes esperados con el conteo de net.spikes() en spikes, 10 e eventos
por unidad oculta o de salida y presentación (0.5 eventos por ms en 20 ms) y 3 pb spikes extra por
evento (25 e con pb 0.5), en percibir y en aprender; y cada sinapsis cambiada (red y lecturas).

Hipótesis C, la necesidad de saber mueve la acción (README 6.28; curiosidad = w > 0): la novedad de lo
que se percibe entra como premio intrínseco al error de TD del actor y del crítico, el alimento
epistémico. Cada línea sensorial lleva su habituación, la suma de su actividad en la vida, n_i (la
depresión de la sinapsis sensorial sobre el detector de novedad; Kakade y Dayan 2002, los conteos de
Bellemare et al. 2016 factorizados por línea). La novedad del percepto x es nu = sum_i x_i (1 + n_i)^-1/2
/ sum_i x_i, en [0, 1]: 1 al nacer y hacia 0 cuando todo lo que llega ya se conoce. Se mide antes de
habituar. Por necesidad: el premio es r_int = w N_exp nu, con N_exp = clip(-tau b / E_eq, 0, 1), donde b
es la media móvil del balance de energía por paso (la interocepción de g3) y tau la de g3: la necesidad
de saber crece cuando lo que se sabe no sostiene la vida y se apaga cuando la sostiene. Cada línea que
se habitúa en un paso es una sinapsis cambiada y se cobra.

Hipótesis D, predecir más lejos que el paso siguiente (README 6.28; prospectiva = (gamma_1, ...)): la
salida suma, por cada gamma_k, un grupo de 4 unidades que anticipa la ocupación futura descontada del
símbolo, P_k(x_t) ~ (1 - gamma_k) sum_j gamma_k^j onehot(s_{t+1+j}): la representación sucesora del
símbolo (Dayan 1993; Stachenfeld, Botvinick y Gershman 2017) con varias escalas de tiempo, como las
funciones de valor generales de Horde (Sutton et al. 2011) y los descuentos diversos de las neuronas de
dopamina (Masset et al. 2025). Cada grupo aprende por TD, en el dominio log-odds, con su propio objetivo
y = (1 - gamma_k) onehot(s_{t-1}) + gamma_k P_k(x_{t-1}), sin aviso del mundo, y su error baja a las
ocultas por la retroalimentación fija al azar, como el de la anticipación: las ocultas aprenden rasgos
que predicen lo que viene, no solo el próximo paso. Como el objetivo de x_{t-2} necesita la predicción de
x_{t-1}, el error de cada grupo llega con un paso de retraso: en el evento de plasticidad del paso t, el
cambio de cada sinapsis suma el término de la anticipación de x_{t-1} (como el default) y el de los
grupos prospectivos de x_{t-2}, con la actividad y la traza presináptica que dejó el evento del paso
anterior (una elegibilidad de dos pasos; sin evento en el paso anterior, solo la anticipación); cada
sinapsis se cobra una vez por evento. Los pesos de los grupos nuevos salen de su propio azar: con
prospectiva vacía la red es la del default, bit a bit. Las unidades nuevas disparan y se cobran.

El valor de lo desconocido (candidata; desconocido = w > 0): un segundo crítico lleva cuánto queda por conocer
desde lo que se percibe. No recibe premio: nace en 1 en cada línea sensorial y aprende con la regla y las
constantes del primero (TD con traza, eta_critico, gamma, lambda) que ahí no hay nada más que hallar, así que baja
solo con las visitas y queda alto en lo que lleva a lo no visitado (los valores E de Choshen, Fox y Loewenstein
2018, un contador que se propaga). V_u(x) = suma x~_i u_i, con x~ = x / suma x, y delta_u = gamma V_u(x') - V_u(x).
El actor aprende con delta + w N_exp delta_u, con la necesidad N_exp de la hipótesis C; el crítico de la vida,
solo con delta: su valor no se infla. No es un premio por estar en un lugar: es el cambio de lo que queda por
conocer, casi 0 al nacer (gamma - 1) y 0 cuando todo se conoce. Cada sinapsis que cambia se cobra.

Explorar en la elección (candidata; explorar = w > 0): el mismo crítico de lo desconocido, pero su delta_u no enseña
al actor de la vida. Enseña a unas preferencias aparte, W_x, que solo sesgan qué acto se elige: la conducta usa las
preferencias del actor más N_exp W_x phi, un corrimiento de la elección y no un cambio de temperatura (el bono de
información en la regla de decisión: Wilson et al. 2014, Gershman 2018). W_x aprende con la regla del actor, con w
delta_u en lugar de delta, y se olvida solo en tau_explorar pasos (4 000, los del período crítico): sin nada nuevo por
conocer, el sesgo se borra. El actor y el crítico de la vida aprenden solo con delta. La elegibilidad usa la probabilidad con que se eligió, sesgo
incluido: su media sobre los actos es 0, así que un error de TD que no depende del acto no escribe nada. Con la
probabilidad propia quedaría escrito (pi_conducta - pi_propia) por el error medio: la exploración pasaría al actor.

El silencio de la vida (silencio=True, con explorar): el sesgo se expresa solo cuando nada de lo que pasa enseña. El
silencio es S = b^2 / q, con b la media móvil del balance de energía por paso (la de g3) y q la de su cuadrado, con el
mismo tiempo: la parte de lo que le pasa que explica un gasto constante. Va de 0 a 1 y no tiene unidades: multiplicar
los premios y los costos por un número no lo cambia. Vale 1 si cada paso le hace lo mismo y cerca de 0 si unos pasos
le hacen algo muy distinto que otros. No hay umbral: el sesgo se multiplica por S. La necesidad es N_exp S: la energía
baja y nada la cambia. W_x aprende siempre que haya algo por conocer: la memoria de cómo explorar está en las
preferencias y el silencio solo decide cuándo se usan, así que tras un premio aislado el sesgo se calla y, si el premio
no vuelve, la red retoma lo que ya sabía hacer.

Lo que sabe la sustenta (sustento=True, con silencio; candidata): el hambre se saca usando lo que se sabe, y se explora por
necesidad solo cuando lo que se sabe no paga. La red lleva la cuenta de lo cobrado que todavía no gastó, C: suma su
ingreso (el cambio de energía más el gasto propio) y resta el gasto, sin bajar de 0. Con C > 0 lo que sabe viene pagando
lo que gasta y el sesgo no se expresa; con C = 0 nunca cobró, o ya se gastó todo lo que cobró. Ingreso menos gasto es el
cambio de energía, así que alcanza con la energía. Un premio P calla el sesgo los P / gasto pasos que ese premio paga, y
nada más. C no pasa de E_eq, la reserva que la red busca tener: haber cobrado mucho alguna vez no la deja sin explorar
para siempre. No hay umbral.

Profundidad (candidata; profundidad = {"columna", "azar", "olvido"}; dendritas/profunda.py): la vuelta del error, hoy fija al azar,
aprende con el mismo producto local que la ida, y las ocultas del mismo ancho nacen en columna. Es lo que hace que las capas de más
paguen en los bancos. Cada sinapsis de la vuelta que cambia se cobra. None es el default, bit a bit. retro = lambda es la forma corta de la
vuelta que aprende sola, sin nacer en columna. Con profundidad = {..., "siguiente": w > 0}, además cada oculta anticipa el estado que viene de
la de abajo y aprende de ese error. Lo que viene de x_{t-2} es x_{t-1}: el error llega con un paso de retraso, como en la hipótesis D, y solo
si hubo evento de plasticidad en los dos pasos y la fuente es la misma. Se cobran la actividad del error y las sinapsis.

La suficiencia es el reposo (candidata; suficiencia = True o un dict; suficiencia.py; README 2.5, regla 10). Lo que abre
la plasticidad es el riesgo de que lo que sabe no alcance, leído en sus fallos y su gasto, y no la energía que tiene. Si no
alcanza, aprende como el default. Si alcanza, está en reposo atento: ni el actor, ni el crítico, ni la corteza cambian, y no
explora, aunque tenga hambre o la vida esté en silencio. Sigue percibiendo, anticipando y contando fallos: dos cercanos la
reabren. En el período crítico aprende siempre.

Guardar lo que alcanza (candidatas; piden la suficiencia). Dejar de aprender no protege lo sabido de lo que se aprende después.
Dos piezas ya hechas, encendidas solo en reposo:
  consolidacion = {..., "reposo": True}   la cadena de variables lentas corre solo en reposo. Mientras la red aprende, la
        variable lenta queda quieta y la rápida es libre: no frena, que fue su daño (README 6.27). En el reposo siguiente, la
        lenta, que guarda lo anterior, y la rápida, que trae lo nuevo, se acercan. Si eso rompe lo nuevo, los fallos reabren.
  sueno = {..., "reposo": True}           el hipocampo guarda episodios mientras la red aprende, y solo en reposo se sondea y
        duerme. La referencia de cada memoria es su error cuando la red estaba en reposo: se cuida lo que se dominó. Repasa
        la anticipación de la corteza; no toca al actor ni al crítico.

Recordar antes de aprender (candidata; ramas = N > 0, el máximo de ramas; pide la suficiencia; ramas.py). Cada neurona tiene varias
ramas y una sola abierta. Lo que alcanza se guarda; cuando deja de alcanzar, prueba lo guardado sin cambiarlo, y solo si nada alcanza
aprende, en una rama nueva. Con ramas = {"donde": "accion", ...} solo el actor y el crítico tienen ramas: la corteza es una, la leen
todas y la cuida el sueño del default.

Leer lo que anticipa (candidata; lee_anticipo = k > 0; README 6.39). El actor y el crítico leen, además de la entrada y las ocultas, lo
que la salida anticipa, k (pred - 1/4): cuatro rasgos que valen 0 cuando la red no anticipa nada. La entrada y las ocultas cambian con la
apariencia de cada problema; lo que se anticipa está en el código de la enseñanza, que es el mismo aunque cambien las líneas. Así lo que
la acción aprendió queda atado a lo que va a pasar y no a cómo se ve, y ante otra apariencia alcanza con aprender a anticipar, que
tiene error en cada paso y no espera al premio. Es la conexión de la capa 5, la que habla con el estriado, y el mapa que se alinea con la
enseñanza de otro sentido (lechuza: Hyde y Knudsen 2001).

Dos controles: con "azar": True, los mismos cuatro rasgos con los pesos de salida del nacimiento, que no aprenden; con "verdad": True, el
símbolo que acaba de llegar, sin corteza: es el techo, y dice cuánto de la ventaja viene de que el mundo da un rótulo común.

El marco propio (candidata; marco = k > 0; README 6.39). Lo mismo sin ningún rótulo del mundo: lo común a dos apariencias son los actos.
Cada línea del ojo tiene una coordenada, w_i, que nace en 0, y lo que se percibe está en c = media de w sobre las líneas encendidas. La
red ajusta w para que el cambio de c sea el acto que acaba de hacer (-1, 0, 1: dos músculos opuestos): si subir enciende la línea j en
lugar de la i, w_j queda una unidad más allá de w_i. No hay premio ni símbolo: es el espacio que se infiere de los propios movimientos. El
actor y el crítico leen dónde está con tres rasgos (de un lado, cerca, del otro), pesados por cuánto conoce esas líneas. Lo que la
acción aprendió en ese marco sirve en otra apariencia apenas las líneas nuevas tienen coordenada. Pide tres actos sobre una recta y que las
últimas líneas de los sentidos sean la copia del acto, que no entran. marco_azar=True es el control: coordenadas sorteadas al nacer, fijas.

El cuerpo y el mundo (candidata; marco_por="ajeno"). Si el juego dibuja también la propia paleta, sus líneas se quedan con la coordenada: el
acto las mueve sin falta. Como en el cerebelo y en el lóbulo eléctrico de los peces, un modelo directo local predice lo que sigue con la
copia del acto y lo que se percibía, y lo que no predice es ajeno. Cada línea encendida aprende, por acto, qué líneas se encienden después,
S; compiten las que nunca se encendieron a la vez, que son los lugares de una misma cosa. Lo ajeno de una cosa es cuánto sorprende adónde va: la media
de 1 - S en todos sus lugares, con S la de la línea que mejor lo anunciaba. Así el eco de otra línea, que esa línea anuncia, no es ajeno. Se
mira adónde va y no cuándo cambia: un lugar es ancho, y cuándo se cruza su borde no lo dice el acto ni en el propio cuerpo. De las líneas encendidas manda la más ajena: la coordenada es la suya, y solo aprende cuando esa se apagó y otra se
encendió. No hay umbral: es una competencia entre lo que se ve a la vez. marco_ejes = ((atrás, adelante), ...) es la forma con cualquier
cantidad de ejes y de actos (marco.py): manda en cada eje lo que obedece a ese eje y además se mueve solo. Con ramas, las coordenadas son una sola
para todas, porque dicen cómo el cuerpo mueve lo que se ve; con marco_rama=True cada rama guarda las suyas, que en reposo y a
prueba no cambian, como todo lo de una rama; lo que anuncia S sigue siendo común.

Soltar el hábito (candidata; soltar = rho > 0; README 6.39). La elegibilidad del actor es (acto - pi) phi: si un acto ya es seguro,
pi = 1 y castigarlo no cambia nada, el mismo defecto que tenía la salida de la corteza antes del error en log-odds (6.12). Con rho > 0,
mientras lo que la red cobra es menos que lo que pierde, las preferencias por los actos en lo que está percibiendo se achican hacia la
indiferencia: W <- W - rho F A (l - media(l)) phi / (1 + |phi|^2), con l = W phi. F = max(0, (P - G) / (P + G)), con G y P las medias
móviles (tau_soltar pasos) de lo que el mundo le da y le quita, sin contar lo que ella gastó, como en suficiencia.py; no tiene unidades. A = max(0, 1 -
error / 0.75), cuánto mejor que al azar anticipa: si falla y no sabe anticipar, lo que falta es de la corteza y el hábito no se
toca; si falla y anticipa bien, el que se equivoca es el actor. Es la variabilidad que aparece cuando la regla cambió sin aviso
(cingulada y noradrenalina: Tervo et al. 2014), hecha local. soltar_por="critico" pide otra cosa en lugar de anticipar bien, y no usa
ningún símbolo: que el fracaso no sorprenda. A = max(0, 1 - D / R), con D y R las medias móviles del cuadrado del error de TD y del premio: la
parte de lo que le pasa que el crítico ya veía venir. Si falla y ya lo veía venir, el que se equivoca es el actor; si falla y la
sorprende, todavía no conoce la situación. soltar_por="siempre" es A = 1, el control.

Sacar una pieza (sin = ("nombre", ...); README 6.38 y regla 11 de 2.5). Cada función del default tiene que ser necesaria, y la
prueba es sacarla. SACABLES dice qué queda en su lugar. Lo que ya se saca con otro argumento no está ahí: sueno=None, modos=0,
salida="h3c", periodo_critico=0, compuerta="siempre", ocultas=(64,), plasticidad="reservorio"; y con genes (senales.Emocion y las
trazas): k_temp_valencia y k_temp_activacion, k_plast_activacion, lam, eta_critico. Con sin=() es el default, bit a bit.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..dendritas.modos import VelocidadPorModo
from ..dendritas.profunda import Siguiente
from ..dendritas.profunda import armar as armar_profundidad
from ..dendritas.profunda import sinapsis_vivas
from ..dendritas.proyeccion import SPK_POR_UNIDAD as SPK_LATERAL
from ..dendritas.proyeccion import ProyeccionHebbiana
from ..dendritas.rala import CapaRala
from ..dendritas.rate import RateNet
from .actos import EMPUJON, Actos
from .busca import Busca, situacion
from .aprendiz import AprendizTresFactores, _Plastica
from .ramas import Ramas
from .suficiencia import Suficiencia
from .turnos import Turnos

PLASTICIDADES = ("completa", "reservorio", "congelada")
COMPUERTAS = ("siempre", "deficit", "azar", "alostatica", "alostatica_sorpresa", "alostatica_informacion")


SALIDAS = ("h3c", "logodds")

# el sueño del default (README 6.26): de episodios, por necesidad y seguro, con los parámetros con que se midió
SUENO_DEFECTO = {"memoria": "episodica", "por_asamblea": 50, "n_dg": 512, "k_dg": 16, "n_sonda": 100, "muestras": 4,
                 "max_ausentes": 8, "n_ausente": 100, "max_repasos": 2000, "chequeo": 50, "margen_fiel": 1e9, "k": 12,
                 "seguro": True, "bloque": 20, "repasos_por_paso": 10, "theta_on": 0.02}

# la red entera del default (README 6.36, 6.39 y 6.41), con los parámetros con que se midió: los recuerdos (ramas.py), soltar el hábito, el marco
# propio con las coordenadas de cada rama (marco.py), y el mismo repaso repartido en la vigilia, porque con ramas en toda la red no se puede dormir
RECUERDOS = {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True, "vuelve": True, "mejora": True}
SUFICIENCIA = {"evidencia": True}                # donde no hay energía que contar no se declara conforme (README 6.36)
SOLTAR, MARCO = 0.01, 6.0
REPASO_DEFECTO = {**SUENO_DEFECTO, "goteo": True}
# lo que la 0.6.0 le suma a la red entera (registro 6.43): el horizonte que sale de cada cuánto le pasa algo, el repaso hacia atrás del camino que llevó a lo
# que no esperaba, y el marco que vuelve a separar las cosas al abrir otra rama
AUREA = 0.6180339887498949       # la parte áurea: ver parejo
HORIZONTE_Y_REPASO = {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "separa": True}

# lo que la 0.7.0 le suma (registro 6.43): el mapa, que es la onda que acomoda el marco, averiguar a dónde lleva cada acto, probar por turnos en lo que no reconoce y notar lo que
# nunca vio; y notar que los actos hacen otra cosa. Las tres primeras piden marco, y la última, un marco por rama: donde el cuerpo no dice qué actos se oponen no existen
MAPA_Y_ACTOS = {"marco_onda": 8, "averigua": 12.0, "turnos": "nuevo", "nunca_visto": True, "actos": True}
DE_RAMAS = ("separa", "turnos", "nunca_visto", "actos")

# examinarse antes de darse por sabida, repartir el azar cuando ya sabe y descansar después de aprobar (registro 6.44 y 6.45). El interruptor del default es CON_EXAMEN; en una red
# suelta, examen=True (las tres piezas), "solo" (nada más que examinarse con la reserva llena) o False
# "mapa": las tres piezas y, si el cuerpo tiene actos opuestos, que cada rama recuerde con qué mapas anduvo y que el final de un intento no se lea como
# efecto de un acto (registro 6.46). "antes": además se examina aunque todavía mejore y sin esperar los 10 fallos del bloque. "todo": además, juntar sin fallar
# lo que pide la vara de siempre durante el examen es aprobar, y si no conoce nada de lo que ve prueba las ramas que alguna vez lo vieron
_TRES = {"examina": True, "llena": True, "descansa": True}
EXAMEN = {True: _TRES, "solo": {"examina": True, "llena": True}, "mapa": _TRES, "antes": {**_TRES, "mejorando": True, "ya": True},
          "todo": {**_TRES, "mejorando": True, "ya": True, "cierra": True}, False: {}}
DEL_MAPA = {"mapas": True, "termina": True}
CON_EXAMEN = False

# con estos argumentos la red es la del default 0.6.0, bit a bit, con un eje o ninguno. Con dos o más, además marco = 6 y marco_ejes: la 0.6.0 no repartía el peso entre los ejes
DEFECTO_060 = {"marco_onda": 0, "averigua": 0.0, "turnos": False, "nunca_visto": False, "actos": False, "examen": False}
# con estos argumentos la red es la del default 0.5.0, bit a bit
DEFECTO_050 = {**DEFECTO_060, "horizonte": 0.0, "consecuencia": False, "rastro": 0.0, "separa": False}
# lo que la versión 0.5.0 cambió (README 6.41): con estos argumentos la red es la del default 0.4.0, bit a bit; sin ramas, el sueño vuelve solo
DEFECTO_040 = {"suficiencia": None, "ramas": 0, "soltar": 0.0, "marco": 0.0}
# lo que la versión 0.4.0 cambió (README 6.37): con estos argumentos la red es la del default 0.3.0, bit a bit
DEFECTO_030 = {**DEFECTO_040, "eta": 0.3, "explorar": 0.0, "silencio": False, "sustento": False, "retro": None}


# piezas que se pueden sacar y qué queda sin cada una (README 6.38)
SACABLES = {
    "reactivacion": "aprende con las activaciones que dejó la percepción, sin volver a propagar la entrada anterior ni pagarla",
    "rafaga": "el error de las ocultas llega sin ráfaga de base: d = h e (Y d_arriba), sin recorte; una unidad paga solo sus eventos",
    "sesgos": "los sesgos de las ocultas y de la salida quedan en 0",
    "modos_1": "la entrada de la oculta 1 aprende con la traza sin frenar y sin circuito lateral",
    "modos_2": "lo mismo en la oculta 2",
    "modos_salida": "lo mismo en la salida",
    "rasgos_actor": "el actor lee solo la entrada",
    "rasgos_critico": "el crítico lee solo la entrada",
    "no_sensorial": "el actor y el crítico no reciben lo que no es de los sentidos: en los juegos, el hambre y la constante",
    "norma_paso": "el paso del actor y del crítico se divide por la norma de la primera percepción y no por la de ahora",
    "prevista": "la necesidad de energía es solo el hambre de ahora, sin la que traería el balance",
    "energia": "g3 abre solo por la necesidad de información",
    "informacion": "g3 abre solo por la necesidad de energía",
    "modo": "la necesidad de información es kappa por el error, sin los modos «aprender» y «consolidado»",
}


class _RedH3c(RateNet):
    """Red en tasas con H3c (la misma inicialización que rate.RateNet).

    salida="h3c": la salida aprende con la regla de ráfagas, d = (p - pb) e / amp. Con pb 0.5, amp
    0.125 y gain 4 el recorte no actúa en la salida, y d = gain e (1 - e) (t - e): exactamente menos el
    gradiente del error cuadrático (t - e)^2 / 2 respecto de la entrada sináptica z = W x + b.
    salida="logodds": d = t - e, el error en el dominio log-odds: menos el gradiente de la entropía
    cruzada binaria de cada unidad logística de salida, dividido por gain (README 3.9). Las ocultas no
    cambian."""

    def __init__(self, sizes, eta, seed, amp=0.125, salida="h3c"):
        super().__init__(sizes, mode="burst", eta=eta, seed=seed, pb=0.5, alpha=4.0)
        if salida not in SALIDAS:
            raise ValueError(f"salida {salida!r}: una de {SALIDAS}")
        self.amp, self.salida = amp, salida
        self.lineal = False             # sin la ráfaga de base (SACABLES): el error de las ocultas, sin recorte
        self.umbral = 0.0               # modo de bajo consumo: cuánto más alto está el umbral de las ocultas

    def forward(self, x):
        if self.umbral == 0.0:
            return super().forward(x)
        e = [np.asarray(x, self.W[1].dtype)]
        for l in range(1, self.L + 1):
            z = self.gain * (self.W[l] @ e[-1] + self.b[l]) - 2.0
            if l < self.L:
                z = z - self.umbral
            e.append((1.0 / (1.0 + np.exp(-z))).astype(self.W[l].dtype))
        return e

    def deltas(self, e, target, mode=None):
        L, amp, pb = self.L, self.amp, self.pb
        d = [None] * (L + 1)
        if self.salida == "logodds":
            d[L] = (target - e[L]).astype(e[L].dtype)
        else:
            h = self.gain * (1 - e[L])
            p = np.clip(pb + amp * h * self.g * (target - e[L]), 0.0, 1.0)
            d[L] = (p - pb) * e[L] / amp
        for l in range(L - 1, 0, -1):
            h = self.gain * (1 - e[l])
            if self.lineal:
                d[l] = h * (self.Y[l] @ d[l + 1]) * e[l]
                continue
            p = np.clip(pb + amp * h * (self.Y[l] @ d[l + 1]), 0.0, 1.0)
            d[l] = (p - pb) * e[l] / amp
        return d


# lo que todavía no se combina con las ramas
SIN_RECUERDOS = ("consolidacion", "repaso", "lee_anticipo", "proyeccion", "rala", "tercer_factor", "prospectiva", "curiosidad", "desconocido",
                 "bajo_consumo", "compuerta_accion")


def resolver(c: dict) -> dict:
    """Los argumentos con cada "defecto" resuelto. La red entera (README 6.41) va junta: suficiencia, ramas, repaso repartido, soltar y marco se
    encienden si no se dijo nada de la suficiencia ni de las ramas y las demás piezas lo permiten, y con ellas lo de la 0.6.0 y la 0.7.0 (6.43). Quien pide una sola, o una pieza con la que no se
    combinan, tiene la red de siempre: lo que falta queda apagado y duerme. El marco, además, pide que el cuerpo diga qué actos se oponen."""
    c = dict(c)
    sin, su = c.get("sin", ()), c.get("sueno", "defecto")
    sin = (sin,) if isinstance(sin, str) else tuple(sin)
    marco, ejes = c.get("marco", "defecto"), c.get("marco_ejes")
    entera = (c.get("ramas", "defecto") == "defecto" and c.get("suficiencia", "defecto") == "defecto" and c.get("plasticidad", "completa") == "completa"
              and "reactivacion" not in sin and not any(c.get(k) for k in SIN_RECUERDOS)
              and (su == "defecto" or not su or ((su.get("goteo") or su.get("hasta_ramas")) and not su.get("reposo")))
              and (marco == "defecto" or not marco or bool(ejes)))
    examen = c.pop("examen", "defecto")
    examen = (CON_EXAMEN if examen == "defecto" else examen) if entera else False
    if c.get("reparte_sabe", "defecto") == "defecto":
        c["reparte_sabe"] = examen not in ("solo", False)
    por = {"suficiencia": ({**SUFICIENCIA, **EXAMEN[examen]}, None), "ramas": (dict(RECUERDOS), 0), "sueno": (dict(REPASO_DEFECTO), SUENO_DEFECTO),
           "soltar_por": ("siempre" if c.get("soltar", "defecto") == "defecto" else "anticipo", "anticipo"), "soltar": (SOLTAR, 0.0),
           "marco": (MARCO / len(ejes) if ejes else 0.0, 0.0)}           # con más ejes no pesa más: se reparte (marco_reparte_criterios.json)
    for k, (si, no) in por.items():
        if c.get(k, "defecto") == "defecto":
            c[k] = si if entera else no
    if c.get("marco_rama", "defecto") == "defecto":
        c["marco_rama"] = bool(entera and c["marco"] and ejes)
    piden = {"marco_onda": c["marco"], "averigua": c["marco"], "actos": c["marco_rama"]}
    for k, no in {**DEFECTO_050, **dict.fromkeys(DE_RAMAS)}.items():
        if k != "examen" and c.get(k, "defecto") == "defecto":
            c[k] = {**HORIZONTE_Y_REPASO, **MAPA_Y_ACTOS}[k] if entera and piden.get(k, True) else no
    for k in DE_RAMAS:                          # son de las ramas; None: lo que ellas digan
        v = c.pop(k)
        if v is not None and isinstance(c["ramas"], dict):
            c["ramas"] = {q: w for q, w in c["ramas"].items() if q != k} | ({k: v} if v else {})
    if examen in ("mapa", "antes", "todo") and isinstance(c["ramas"], dict) and c["ramas"].get("actos"):
        c["ramas"] = {**c["ramas"], **DEL_MAPA}
    if examen == "todo" and isinstance(c["ramas"], dict) and c["ramas"].get("nunca_visto"):
        c["ramas"] = {**c["ramas"], "vieron": True}
    c["logro"] = dict(c["logro"]) if c.get("logro") else None
    return c


def con_cuerpo(kw: dict, opuestos) -> dict:
    """Lo que el cuerpo sabe de sí: qué actos se oponen, un par (atrás, adelante) por eje. No es una pista del desafío. Un mundo que no lo dice queda
    sin marco. Si el experimento ya dijo algo del marco, manda el experimento."""
    if "marco" not in kw and opuestos:
        kw.setdefault("marco_ejes", tuple(opuestos))
    return kw


class CerebroTasas(AprendizTresFactores):
    predice = True
    SPK_POR_UNIDAD = 10.0

    def __init__(self, n_entrada: int, n_acciones: int, genoma, rng: np.random.Generator,
                 plasticidad: str = "completa", compuerta: str = "alostatica_informacion", ocultas=(32, 32),
                 eta: float = 0.1, amp: float = 0.125, resolucion: float = 1e-6, semilla: int = 0,
                 escala_rasgos: float = 1.0, p_azar: float = 0.0, tau: float = 1000.0,
                 kappa: float = 0.5, tau_balance: float = 100.0, tau_error: float = 100.0,
                 sentidos=None, eps_pred: float = 0.05, theta: float = 0.7, delta: float = 0.05,
                 tau_lento: float = 1000.0, periodo_critico: int = 4000, proyeccion: float = 0.0,
                 salida: str = "logodds", modos: float = 0.3, sueno: dict | str | None = "defecto", rala: int = 0,
                 rala_activas: int = 16, repaso: dict | None = None, tercer_factor: float = 0.0,
                 accion_reposo: int | None = 0, compuerta_accion: dict | None = None,
                 consolidacion: dict | None = None, bajo_consumo: dict | None = None,
                 curiosidad: float = 0.0, prospectiva=(), desconocido: float = 0.0, explorar: float = 1000.0,
                 tau_explorar: float = 4000.0, silencio: bool = True,
                 sustento: bool = True, suficiencia: bool | dict | str | None = "defecto", precios=(0.0004, 1.0e-6, 4.0e-8),
                 ramas: int | dict | str = "defecto", profundidad: dict | None = None,
                 retro: float | None = 0.0, sin=(), lee_anticipo: float | dict = 0.0, soltar: float | str = "defecto", tau_soltar: float = 500.0,
                 marco: float | str = "defecto", eta_marco: float = 0.3, marco_azar: bool = False,
                 soltar_por: str = "defecto", marco_por: str = "todas", marco_ejes=None, marco_rama: bool | str = "defecto", marco_onda: int | str = "defecto", averigua: float | str = "defecto",
                 horizonte: float | str = "defecto", recorte: float = 5.0,
                 consecuencia: bool | str = "defecto", suerte: bool = False, rastro: float | str = "defecto", media: bool = False, rastro_malo: bool = False,
                 rastro_siempre: bool = False, rastro_lam: float = 1.0, pulso: float = 1.0, pulso_por: str = "energia", cuida: bool = False, reparte: bool = False,
                 reparte_sabe: bool | str = "defecto", parejo: bool = False, logro: dict | None = None, separa: bool | str = "defecto", turnos: bool | str = "defecto",
                 nunca_visto: bool | str = "defecto", actos: bool | str = "defecto", examen: bool | str = "defecto"):
        if plasticidad not in PLASTICIDADES:
            raise ValueError(f"plasticidad {plasticidad!r}: una de {PLASTICIDADES}")
        if compuerta not in COMPUERTAS:
            raise ValueError(f"compuerta {compuerta!r}: una de {COMPUERTAS}")
        c = resolver(dict(suficiencia=suficiencia, ramas=ramas, plasticidad=plasticidad, sueno=sueno, sin=sin, consolidacion=consolidacion, repaso=repaso,
                          lee_anticipo=lee_anticipo, proyeccion=proyeccion, rala=rala, tercer_factor=tercer_factor, prospectiva=prospectiva,
                          curiosidad=curiosidad, desconocido=desconocido, bajo_consumo=bajo_consumo, compuerta_accion=compuerta_accion, soltar=soltar,
                          soltar_por=soltar_por, marco=marco, marco_ejes=marco_ejes, marco_rama=marco_rama, horizonte=horizonte,
                          consecuencia=consecuencia, rastro=rastro, logro=logro, separa=separa, marco_onda=marco_onda, averigua=averigua,
                          turnos=turnos, nunca_visto=nunca_visto, actos=actos, examen=examen, reparte_sabe=reparte_sabe))
        reparte_sabe = c["reparte_sabe"]
        suficiencia, ramas, sueno, soltar, soltar_por, marco, marco_rama = (
            c[k] for k in ("suficiencia", "ramas", "sueno", "soltar", "soltar_por", "marco", "marco_rama"))
        horizonte, consecuencia, rastro, marco_onda, averigua = (c[k] for k in ("horizonte", "consecuencia", "rastro", "marco_onda", "averigua"))
        self.logro = c["logro"]                 # el premio por el resultado: lo calcula el agente, que es quien premia (senales.Logro)
        self.sin = frozenset((sin,) if isinstance(sin, str) else sin)
        if self.sin - set(SACABLES):
            raise ValueError(f"sin {sorted(self.sin - set(SACABLES))}: solo {sorted(SACABLES)}")
        if "reactivacion" in self.sin and ramas:
            raise ValueError("sin reactivacion no se combina con ramas, que cambian los pesos entre percibir y aprender")
        self.n_entrada = n_entrada
        self.n_acciones = n_acciones
        # suficiencia; precios: lo que cuesta vivir un paso, un spike y una sinapsis (los del mundo digital)
        self.suf = Suficiencia(**(suficiencia if isinstance(suficiencia, dict) else {})) if suficiencia else None
        self.precios = tuple(float(v) for v in precios)
        self.g = genoma
        self.rng = rng
        self.azar_evento = np.random.default_rng(semilla + 7919)
        self.plasticidad = plasticidad
        self.compuerta = compuerta
        self.p_azar = float(p_azar)
        self.tau = float(tau)
        self.kappa = float(kappa)
        self.a_bal = 1.0 / float(tau_balance)
        self.a_err = 1.0 / float(tau_error)
        self.a_lento = 1.0 / float(tau_lento)
        self.theta = float(theta)
        self.delta = float(delta)
        self.periodo_critico = int(periodo_critico)
        self.resolucion = resolucion
        self.escala_rasgos = escala_rasgos
        self.eps_pred = eps_pred
        self.sentidos = np.arange(n_entrada) if sentidos is None else np.asarray(sentidos)
        # capa rala fija (README 6.20; rala.py) entre la entrada sensorial y las ocultas, con rala = N > 0
        self.capa_rala = (CapaRala(len(self.sentidos), int(rala), int(rala_activas), semilla)
                          if rala and rala > 0 else None)
        n_red = self.capa_rala.N if self.capa_rala is not None else len(self.sentidos)
        self.red = _RedH3c([n_red, *ocultas, 4], eta=eta, seed=semilla, amp=amp, salida=salida)
        self.red.lineal = "rafaga" in self.sin
        self.k_spk = self.SPK_POR_UNIDAD * (1 if self.red.lineal else 1 + 3 * self.red.pb)
        if profundidad is not None or plasticidad != "completa":
            retro = None           # profundidad ya dice cómo es la vuelta, y sin ocultas que aprendan no hace falta
        self.prof = armar_profundidad(self.red, profundidad, retro)
        w_sig = float((profundidad or {}).get("siguiente", 0.0))
        if w_sig > 0 and prospectiva:
            raise ValueError("siguiente no se combina con prospectiva")
        self.sig = Siguiente(self.red, w_sig, semilla) if w_sig > 0 else None
        if self.prof is not None and plasticidad != "completa":
            raise ValueError("profundidad pide toda la plasticidad")
        L = self.red.L
        # hipótesis D (README 6.28): grupos prospectivos de la salida, uno por gamma, con su propio azar
        # (la red común queda igual a la del default)
        self.gammas_p = tuple(float(x) for x in (prospectiva or ()))
        if any(not 0.0 < x < 1.0 for x in self.gammas_p):
            raise ValueError("prospectiva: cada gamma en (0, 1)")
        if self.gammas_p:
            if sueno or proyeccion > 0:
                raise ValueError("prospectiva no se combina con el sueño ni con la proyección")
            red = self.red
            rp = np.random.default_rng([semilla, 6230])
            n_ant, nk = red.sizes[L - 1], 4 * len(self.gammas_p)
            f32 = red.W[L].dtype
            red.W[L] = np.concatenate([red.W[L], (rp.standard_normal((nk, n_ant)) / np.sqrt(n_ant)).astype(f32)])
            red.b[L] = np.concatenate([red.b[L], np.zeros(nk, f32)])
            red.Y[L - 1] = np.concatenate([red.Y[L - 1], (rp.standard_normal((n_ant, nk)) / np.sqrt(n_ant)).astype(f32)],
                                          axis=1)
            red.sizes = list(red.sizes)
            red.sizes[L] = 4 + nk
        self._ev_ant = None        # (paso, actividad, trazas) de la muestra del último evento (D)
        self._s_ant = -1           # símbolo que llegó en el paso anterior y si su transición valía (D)
        self._valido_ant = False
        # hipótesis C (README 6.28): habituación de cada línea sensorial y premio intrínseco por necesidad
        self.w_cur = float(curiosidad)
        self.conteo = np.zeros(len(self.sentidos)) if self.w_cur > 0 else None
        self.novedad = 0.0
        self.r_int = 0.0
        # el valor de lo desconocido: un segundo crítico sin premio, que nace en 1 y decae con lo que se conoce
        self.w_des = float(desconocido)
        self.delta_u = 0.0
        if self.w_des > 0:
            if self.w_cur > 0:
                raise ValueError("desconocido no se combina con curiosidad")
            n_s = len(self.sentidos)
            self.u_des, self.e_des = np.ones(n_s), np.zeros(n_s)
            self._v_des = None          # V_u de la percepción anterior y la potencia de su entrada
            self._p_des = 1.0
        # explorar en la elección: el mismo crítico enseña a unas preferencias aparte, que solo sesgan la elección
        self._desobedecio = False
        # cuida (candidata; registro 6.45): el peligro conocido. Cuando el estado vale menos de lo habitual y lo que anticipa se cumple, prueba menos: tanto
        # menos cuanto más bajo, y nada a un desvío estándar. Si lo que anticipa falla, el mundo cambió y prueba como siempre
        # reparte (candidata; registro 6.45): el mismo azar, sin rachas. Cada acto acumula la probabilidad que le tocaba y no usó; sale el que más debe, como
        # neuronas que integran hasta el umbral y compiten. Cada acto sale tantas veces como antes, pero los desvíos no se amontonan
        # parejo (candidata): también sin rachas, y sin deuda. El sorteo no es una moneda por paso: avanza siempre lo mismo, la parte áurea de la vuelta, que
        # es la que reparte más parejo cualquier intervalo. Con él elige según la política de ahora: lo que no hizo en otro momento no se arrastra
        self.parejo, self.fase_u = bool(parejo), None
        # reparte_sabe: solo cuando no aprende, en reposo o con una rama a prueba. Mientras aprende hace falta la moneda: el actor supone que cada acto salió con la
        # probabilidad que le da la política, y repartido no es así; aprendiendo con él, CartPole no se domina
        self.reparte_sabe = bool(reparte_sabe)
        self.reparte, self.debe = bool(reparte), np.zeros(n_acciones)
        self.cuida, self.v_media, self.v_cuad = bool(cuida), 0.0, 0.0
        self.w_exp = float(explorar)
        self.tau_exp = float(tau_explorar)
        self.silencio = bool(silencio)
        self.sustento = bool(sustento)
        if self.sustento and not (self.silencio and self.w_exp > 0):
            raise ValueError("sustento pide explorar y silencio")
        self.cobrado = 0.0          # lo cobrado que todavía no gastó (solo con sustento)
        self.potencia = 0.0         # media móvil del cuadrado del cambio de energía por paso (solo con silencio)
        self.sesgo_exp = np.zeros(n_acciones)
        if self.w_exp > 0:
            if self.w_cur > 0 or self.w_des > 0:
                raise ValueError("explorar no se combina con curiosidad ni con desconocido")
            n_s = len(self.sentidos)
            self.u_des, self.e_des = np.ones(n_s), np.zeros(n_s)
            self._v_des = None
            self._p_des = 1.0
        self.capas = {"completa": list(range(1, L + 1)), "reservorio": [L], "congelada": []}[plasticidad]
        # etapa 5, segunda prueba: proyección ortogonal hebbiana (proyeccion.py) con tau = proyeccion > 0;
        # la captura la disparan la transición de g3 a «aprender» y la novedad sensorial
        self.ph = (ProyeccionHebbiana(self.red.sizes, self.capas, proyeccion, semilla)
                   if proyeccion > 0 and self.capas else None)
        # velocidad propia por modo, local (README 6.14; modos.py), con eps = modos > 0
        self.vm = (VelocidadPorModo(self.red.sizes, self.capas, modos, semilla)
                   if modos > 0 and self.capas else None)
        fuera = {l for l, x in ((1, "modos_1"), (2, "modos_2"), (L, "modos_salida")) if x in self.sin}
        if "modos_2" in self.sin and L < 3:
            raise ValueError("sin modos_2 pide dos ocultas")
        if self.vm is not None and fuera:       # los circuitos que quedan nacen iguales a los del default
            self.vm.circ = {l: c for l, c in self.vm.circ.items() if l not in fuera}
            self.vm.capas = list(self.vm.circ)
            self.vm = self.vm if self.vm.circ else None
        if self.vm is not None and self.ph is not None:
            raise ValueError("modos y proyeccion no se combinan en el cerebro")
        # etapa 5, octava prueba (README 6.18): sueño con repaso generativo (dendritas/repaso.py). El
        # hipocampo codifica y la presión crece solo en los eventos de aprendizaje, que abre la
        # necesidad; dormida, la red no actúa, no percibe ni aprende del mundo y repasa
        # repasos_por_paso muestras generadas por paso, que se cobran como aprender
        self.hip = self.presion = self.sn = None
        self.rest = None
        self.pendientes = 0
        self.goteo = False          # repasar sin dormir (candidata; _gotear)
        self.cobra_hipocampo = False
        self.hip_sin_cobrar = {"spk_giro": 0.0, "syn_guardar": 0.0}      # README 6.38: lo que el hipocampo hace y el mundo no cobraba
        self._durmio = False        # el paso anterior fue de sueño
        self._chequeo = 0
        self.sueno_reposo = False
        # dormida, el acto de reposo del mundo (0: esperar en W4); None repite el último acto
        self.accion_reposo = accion_reposo
        self._a_prev = 0
        # sueño seguro (README 6.26): la alarma queda pendiente hasta un rato seguro
        self.seguro = False
        self.bloque = 0
        self._alarma = False
        self._repasos_alarma = 0
        if sueno:
            from ..dendritas.repaso import Hipocampo, PresionSueno, SuenoPorNecesidad
            from ..dendritas.tope import bytes_corteza
            su = dict(sueno)
            # el hipocampo guarda y genera la entrada de la red: el código ralo si hay capa rala
            kw_hip = {x: su[x] for x in ("n_max", "n_min", "theta_ctx", "prioridad", "separacion", "indice") if x in su}
            if su.get("restituye"):         # el sueño devuelve la actividad de la corteza (candidata; restituir.py)
                from ..dendritas.restituir import Restitucion
                if "theta_on" not in su or self.plasticidad != "completa":
                    raise ValueError("restituye pide el sueño por necesidad y toda la plasticidad")
                self.rest = Restitucion(self.red.sizes, su["restituye"], su.get("sonda_actividad", False))
                kw_hip["n_act"] = self.rest.n_act
            if "theta_on" in su:
                # etapa 5, novena prueba (README 6.23): el sueño lo dispara el olvido detectado
                self.sn = SuenoPorNecesidad(self.red.sizes[0], semilla, k=int(su.get("k", 12)),
                                            **{x: su[x] for x in ("n_sonda", "theta_on", "theta_off",
                                                                  "muestras", "max_ausentes", "n_ausente",
                                                                  "max_repasos", "chequeo", "margen_fiel",
                                                                  "memoria", "por_asamblea", "n_dg", "k_dg", "acotado")
                                               if x in su},
                                            bytes_corteza=bytes_corteza(self.red), **kw_hip)
                self.hip = self.sn.hip
                # sueño seguro (README 6.26): en ratos de a lo sumo `bloque` repasos, con la energía llena
                # y sin racha en juego
                self.seguro = bool(su.get("seguro", False))
                self.bloque = int(su.get("bloque", 20))
            else:
                self.hip = Hipocampo(self.red.sizes[0], int(su.get("k", 12)), semilla, **kw_hip)
                self.presion = PresionSueno(float(su["umbral"]), float(su["repasos_por_unidad"]))
            self.repasos_por_paso = int(su.get("repasos_por_paso", 10))
            self.cobra_hipocampo = bool(su.get("cobra_hipocampo", False))
            # repasar sin dormir (candidata): la misma alarma, sin bloque
            self.goteo = bool(su.get("goteo", False))
            self.reserva = float(su.get("reserva", 0.05))
            if self.goteo and (not self.seguro or su.get("reposo") or not 0.0 < self.reserva <= 1.0):
                raise ValueError("goteo pide el sueño por necesidad y seguro, no va con el sueño solo en reposo, y la reserva está en (0, 1]")
            self.sueno_reposo = bool(su.get("reposo", False))
            if self.sueno_reposo and (self.sn is None or self.suf is None):
                raise ValueError("el sueño en reposo pide el sueño por necesidad y la suficiencia")
        # compuerta de la acción (README 6.23): la plasticidad del actor y del crítico sujeta a la
        # necesidad, como la de la corteza; None es el default (aprenden en cada paso)
        self.ca = None
        if compuerta_accion:
            ca = dict(compuerta_accion)
            self.ca = {"umbral": float(ca.get("umbral", 9.0)), "n0": float(ca.get("n0", 1000.0)),
                       "a": 1.0 / float(ca.get("tau", tau_lento)), "v": 0.0, "n": 0.0, "G": 1.0}
        # leer lo que anticipa y soltar el hábito (README 6.39)
        la = lee_anticipo if isinstance(lee_anticipo, dict) else {"k": lee_anticipo}
        if set(la) - {"k", "azar", "verdad"} or (la.get("azar") and la.get("verdad")):
            raise ValueError("lee_anticipo: un número, o un dict con k y uno de los controles, azar o verdad")
        self.k_ant, self.ant_azar, self.ant_verdad = float(la.get("k", 0.0)), bool(la.get("azar", False)), bool(la.get("verdad", False))
        self.k_marco, self.eta_marco = float(marco), float(eta_marco)
        self.ejes = None
        if marco_ejes and self.k_marco > 0:
            from .marco import MarcoPropio
            nm = len(self.sentidos) - n_acciones
            self.ejes = MarcoPropio(nm, n_acciones, marco_ejes, eta_marco, self.a_lento, resolucion,
                                    np.random.default_rng([semilla, 6390]).standard_normal(len(marco_ejes) * nm) if marco_azar else None, marco_onda, averigua)
        elif marco_onda or averigua:
            raise ValueError("marco_onda y averigua piden marco_ejes")
        if self.k_marco < 0 or (self.k_marco > 0 and ((n_acciones != 3 and self.ejes is None) or repaso)):
            raise ValueError("marco pide tres actos y no se combina todavía con el repaso despierto")
        if self.k_marco > 0 and ramas and (self.ejes is None or (isinstance(ramas, dict) and ramas.get("mantiene"))):
            raise ValueError("el marco se combina con ramas en la forma con ejes, y todavía no con el mantenimiento")
        self.marco_rama = bool(marco_rama)
        if self.marco_rama and (self.ejes is None or not ramas):
            raise ValueError("marco_rama pide marco_ejes y ramas")
        self.n_marco = len(self.sentidos) - n_acciones
        self.w_marco, self.n_visto = np.zeros(max(self.n_marco, 0)), np.zeros(max(self.n_marco, 0))
        self.marco_azar = bool(marco_azar) and self.k_marco > 0
        if self.marco_azar:
            self.w_marco = np.random.default_rng([semilla, 6390]).standard_normal(self.n_marco)
        if marco_por not in ("todas", "ajeno") or (marco_por != "todas" and marco_azar):
            raise ValueError("marco_por: todas o ajeno, y el marco sorteado va con todas")
        self.marco_ajeno = marco_por == "ajeno" and self.k_marco > 0
        if self.marco_ajeno:                # qué anuncia cada línea con cada acto, y cuánto sorprende y cuánto se vio
            self.A_marco = np.zeros((n_acciones, self.n_marco, self.n_marco))
            self.ajeno, self.cambia = np.zeros(self.n_marco), np.zeros(self.n_marco)
            self.juntas = np.zeros((self.n_marco, self.n_marco), bool)      # líneas que alguna vez se encendieron a la vez
        self._z_marco = None                # las líneas encendidas en la percepción anterior
        self._gana_marco = None             # la línea que mandaba
        self.lugar = np.zeros(3)
        self.rho = float(soltar)
        self.a_sol = 1.0 / float(tau_soltar)
        if soltar_por not in ("anticipo", "critico", "siempre"):
            raise ValueError("soltar_por: anticipo, critico o siempre")
        self.sol_por = soltar_por
        self._v_ant, self.err2, self.pre2 = None, 0.0, 0.0      # el valor anterior y los cuadrados del error de TD y del premio
        self.gana = self.pierde = 0.0       # medias móviles de lo que el mundo da y quita (solo con soltar)
        if self.k_ant < 0 or self.rho < 0:
            raise ValueError("lee_anticipo y soltar no pueden ser negativos")
        if (self.k_ant > 0 and (ramas or repaso)) or (self.rho > 0 and repaso):
            raise ValueError("lee_anticipo no se combina todavía con ramas, ni ninguno de los dos con el repaso despierto")
        self._salida0 = self.red.W[L].copy() if self.k_ant > 0 and self.ant_azar else None
        self.n_rasgos = n_entrada + int(sum(ocultas))       # hasta dónde llegan la entrada y las ocultas en phi
        nf = self.n_rasgos + (4 if self.k_ant > 0 else 0) + (0 if self.k_marco <= 0 else 3 if self.ejes is None else 3 * len(self.ejes.ejes))
        self.nf = nf
        self.W_a = _Plastica(np.zeros((n_acciones, nf)))
        self.w_c = _Plastica(np.zeros((1, nf)))
        if self.w_exp > 0:
            self.W_x = np.zeros((n_acciones, nf))
        self.phi = np.zeros(nf)
        self._norma0 = None         # sin norma_paso: la norma de la primera percepción
        self.mira = None            # sin no_sensorial: qué líneas de la entrada ven el actor y el crítico
        if "no_sensorial" in self.sin:
            self.mira = np.zeros(n_entrada)
            self.mira[self.sentidos] = 1.0
        self.pi = np.ones(n_acciones) / n_acciones
        self.valor = 0.0
        self.pred = np.full(4, 0.25)
        self._x_prev = None
        self.h = np.zeros(sum(ocultas))      # actividad de las ocultas en la última percepción
        self._E_prev = None
        self.balance = 0.0          # media móvil de dE por paso (interocepción)
        # hasta dónde mira: gamma es el descuento de ahora. Con horizonte, sale de cada cuánto cobra (_mirar_lejos)
        self.horizonte, self.recorte, self.gamma = float(horizonte), float(recorte), float(genoma.gamma)
        self.t_cobro, self.intervalo = 0, 0.0
        self.consecuencia, self.comun = bool(consecuencia), 0.0       # lo que el mundo da o quita en un paso cualquiera
        # suerte: lo cobrado sin esperarlo, cuando hacía mucho que no le salía, no cuenta como lo que ya sabe hacer: no calla la
        # exploración (_que_sabia). Un acierto cada tanto por azar, en un juego donde se acierta seguido, sí cuenta
        self.suerte, self.bal_exp, self._pago, self._V_ant = bool(suerte), 0.0, None, 0.0
        # rastro: al cobrar lo que no esperaba, repasa hacia atrás el camino que lo trajo (_repasar_camino), tanto más cuanto más
        # hacía que no le salía (raro) y cuanto más exploraba en cada paso: lo que encontró la exploración se lo enseña al actor.
        # rastro_siempre: control, siempre con todo el paso
        self.rastro_siempre, self.t_bien, self.raro, self._n_exp = bool(rastro_siempre), 0, 0.0, 0.0
        self.t_mal = 0
        self.pulso = float(pulso)       # cuánto azar le queda al elegir cuando no le falta nada (1: el de siempre)
        # de dónde sale lo que falta: energia, la que pierde; fallo, cuánto le pasa lo malo contra lo peor que le fue; ambos, la mayor de
        # las dos; margen, cuánto se despega su mejor acto; rama, como fallo pero cada rama con su cuenta, que en una copia nueva empieza de cero;
        # sabe, igual, y además todo el azar mientras lo que sabe no alcanza
        if pulso_por not in ("energia", "fallo", "ambos", "margen", "rama", "sabe", "rama_evi", "rama_nec", "rama_dos"):
            raise ValueError(f"pulso_por {pulso_por!r}")
        # rama_evi: además, el azar vuelve si cobra menos que cuando mejor le fue; el que no cobra no tiene evidencia de que sabe. bien: lo cobrado sobre
        # lo que está en juego, lo pone el agente (senales.Logro). rama_nec: además, con necesidad de energía no baja. rama_dos: las dos
        self.bien = 0.0
        self.pulso_por, self.fallo, self.fallo_max, self.confianza = pulso_por, 0.0, 0.0, 0.0
        self.rastro_lam = float(rastro_lam)     # 1: todo el camino responde por el final; menos: más, el paso en que el valor cambió
        self.rastro, self.camino, self._hubo = float(rastro), deque(), 0
        self._sale = False
        self._tramo, self._spk_actuar = 0.0, 0.0          # practica.py, ahorra
        self._alta, self._fin = -np.inf, 0                # lo más llena que estuvo la reserva, y si terminó un intento: 1 cobró, -1 falló
        self.busca = None                                 # ¿habrá una manera mejor? (busca.py)
        self._limpio = True                               # en lo que va del intento hizo siempre lo que prefería
        self.rastro_malo = bool(rastro_malo)        # también repasa el camino que llevó a lo malo, tanto más cuanto más hacía que no le pasaba
        # media: el premio se siente contra el habitual, así mirar lejos no es sumar lo que siempre cuesta vivir
        self.media, self.r_media = bool(media), 0.0
        self.error = 0.75           # media móvil del error de anticipación (azar con 4 símbolos)
        self.error_lento = 0.75     # la misma, lenta: el error esperado en este contexto
        self.aprendiendo = True     # modo de la necesidad de información (alostatica_informacion)
        self._spk = 0
        self._syn = 0
        self._T = np.eye(4, dtype=np.float32)
        self.cuenta = dict(spk_percibir=0.0, spk_aprender=0.0, syn_red=0.0, syn_lectura=0.0,
                           eventos=0, necesidad=0.0, compuerta=0.0, pasos=0, validos=0,
                           modo_aprender=0, capturas=0, syn_lateral=0.0, spk_lateral=0.0,
                           suenos=0, repasos=0, pasos_dormido=0, spk_sueno=0.0, syn_sueno=0.0,
                           spk_sonda=0.0, sondas=0, alarmas=0,
                           spk_rala_percibir=0.0, spk_rala_aprender=0.0,
                           barridos=0, repasadas=0, spk_repaso=0.0, syn_repaso=0.0,
                           eventos_tf=0, syn_tf=0.0, syn_novedad=0.0, r_int=0.0,
                           novedad=0.0, necesidad_explorar=0.0, eventos_prospectivos=0)
        self._e = None              # activaciones de la última percepción
        self._nec, self._E = 0.0, None
        self.ultimo_resultado = (0, False)
        # repaso despierto (H1): la sorpresa de este paso y su escala lenta
        self.rd = None
        if repaso:
            r = dict(repaso)
            self.rd = {"kappa": float(r.get("kappa", 3.0)), "largo": int(r.get("largo", 32)),
                       "tau": float(r.get("tau", 1000.0))}
            self._esc_delta = None
            self._esc_err = 0.75
            self._z_delta = self._z_err = 0.0
            self._refractario = 0
            self.azar_repaso = np.random.default_rng(semilla + 6011)
        # tercer factor en las ocultas (H2): retroalimentación fija al azar desde el actor y el crítico y
        # la elegibilidad de cada sinapsis oculta
        self.tf = float(tercer_factor)
        self.capas_tf = [l for l in self.capas if l < L] if self.tf > 0 else []
        if self.capas_tf:
            rb = np.random.default_rng(semilla + 6007)
            self.B_tf = {l: rb.standard_normal((self.red.sizes[l], n_acciones)) for l in self.capas_tf}
            self.b_tf = {l: rb.standard_normal(self.red.sizes[l]) for l in self.capas_tf}
            self.E_tf = {l: np.zeros((self.red.sizes[l], self.red.sizes[l - 1] + 1)) for l in self.capas_tf}
            self.azar_tf = np.random.default_rng(semilla + 6029)
        if self.w_des > 0:
            self.cuenta.update(syn_desconocido=0.0, delta_u_abs=0.0, valor_desconocido=0.0)
        if self.w_exp > 0:
            self.cuenta.update(syn_desconocido=0.0, delta_u_abs=0.0, valor_desconocido=0.0, syn_explorar=0.0,
                               sesgo_explorar=0.0)
        if self.ca is not None:
            self.cuenta.update(ganancia_accion=0.0, sorpresas_accion=0, pasos_accion=0)
        # consolidación en la sinapsis (dendritas/consolidacion.py): variables lentas acopladas a cada peso
        # del actor y del crítico (donde "accion") o de toda la red ("toda"). tasa escala la plasticidad del
        # actor y del crítico; con variables = 1 y tasa < 1 es el control que solo aprende más despacio
        self.cadenas = []
        self.cadena_reposo = False
        self.tasa_accion = 1.0
        if consolidacion:
            from ..dendritas.consolidacion import Cadena
            co = dict(consolidacion)
            donde = co.pop("donde", "accion")
            self.cadena_reposo = bool(co.pop("reposo", False))
            if self.cadena_reposo and self.suf is None:
                raise ValueError("consolidar en reposo pide la suficiencia")
            if donde not in ("accion", "toda"):
                raise ValueError(f"donde {donde!r}: accion o toda")
            self.tasa_accion = float(co.pop("tasa", 1.0))
            pesos = [self.W_a.w, self.w_c.w]
            if donde == "toda":
                pesos += [x for l in self.capas for x in (self.red.W[l], self.red.b[l])]
            self.cadenas = [(w, Cadena(w, resolucion=resolucion, **co)) for w in pesos]
            self.cuenta.update(syn_consolidar=0.0, recorrido_accion=0.0)
            self._ancla = [self.W_a.w.copy(), self.w_c.w.copy()]
        if self.prof is not None:
            self.cuenta.update(syn_vuelta=0.0, syn_siguiente=0.0, spk_siguiente=0.0, eventos_siguiente=0)
        # modo de bajo consumo: la deuda sostenida sube el umbral de las ocultas
        self.bc = None
        if bajo_consumo:
            bc = dict(bajo_consumo)
            self.bc = {"kappa": float(bc["kappa"]), "a": 1.0 / float(bc.get("tau", 1000.0)), "m": 0.0,
                       "fijo": bool(bc.get("fijo", False))}
            if self.bc["fijo"]:             # control: el mismo umbral más alto, sin mirar la energía
                self.bc["m"] = 1.0
                self.red.umbral = self.bc["kappa"]
            self.cuenta.update(modo_bajo=0.0)

        self.ram = None
        self.ram_accion = False
        if ramas:
            kr = dict(ramas) if isinstance(ramas, dict) else {"maximo": int(ramas)}
            donde = kr.pop("donde", "toda")
            if donde not in ("accion", "toda"):
                raise ValueError(f"ramas: donde {donde!r}: accion o toda")
            self.ram_accion = donde == "accion"
            if self.suf is None or self.cadenas or self.plasticidad != "completa" or self.sueno_reposo:
                raise ValueError("ramas pide la suficiencia y toda la plasticidad, y no se combina con la consolidación ni con el sueño "
                                 "solo en reposo")
            self.hasta_ramas = bool(sueno and sueno.get("hasta_ramas"))
            if sueno and not self.ram_accion and not self.goteo and not self.hasta_ramas:       # el goteo sí: se mide si sirve de algo repasar en la rama abierta
                raise ValueError("ramas en toda la red no se combinan con el sueño, que cambiaría la rama abierta: sueno=None, "
                                 "o ramas solo en la acción")
            kr["azar"] = semilla if kr.get("azar") else None
            if kr.get("orden") == "azar":
                kr["semilla"] = semilla
            self.ram = Ramas(self.sinapsis_de_rama(donde), self.red.sizes[0], **kr)
            self.ram.decide = self._decide_rama
            self.ram.ojo = len(self.sentidos) - n_acciones
            if self.suf.evidencia and self.ram_accion:
                raise ValueError("evidencia con ramas: solo en toda la red")
            if self.ram.con_turnos and self.ejes is not None:           # sin marco no hay cómo leer lo de otra rama
                self.ram.turnos = Turnos(self.nf - 3 * len(self.ejes.ejes), self.k_marco, self.ram.en_lo_nuevo)
            if self.ram.con_actos:
                if not self.marco_rama:
                    raise ValueError("actos: solo con marco_rama")
                self.ejes.compara = True
                self.ram.marco, self.ram.actos = self.ejes, Actos(n_acciones, len(self.ejes.ejes), self.ejes.n, self.ejes.lento, self.ram.tantea, self.ram.repetido, self.ram.mueve)
                self.ram.actos.limpia = self.ram.limpia
            if self.ram.busca:
                if self.ejes is None or not (self.consecuencia or self.rastro > 0):
                    raise ValueError("busca: pide marco, que dice qué acto deshace a cuál, y que note las consecuencias")
                self.busca = Busca(n_acciones, self.ejes.contrario, self.ram.busca, self.ram.busca_veces)
            self.cuenta.update(syn_ramas=0.0)

    # ------------------------------------------------------------------ compuerta
    @property
    def sabe(self) -> bool:
        """Lo que sabe alcanza (suficiencia.py). Siempre falso sin la pieza y en el período crítico."""
        return self._vigila and not (self.ram is not None and self.ram.practicando)

    @property
    def _vigila(self) -> bool:
        """Cuenta fallos para notar que dejó de alcanzar: en reposo, y también mientras practica en una copia (practica.py)."""
        return self.suf is not None and self.suf.cerrada and self.cuenta["pasos"] > self.periodo_critico

    def _hambre(self, E: float) -> float:
        E_eq = self.g.E_eq
        return float(np.clip(2.0 * (E_eq - E) / E_eq, 0.0, 1.0))

    def probabilidad_evento(self, necesidad: float, E: float | None = None) -> float:
        c = self.compuerta
        if self.sabe or (self.ram_accion and self._vigila):      # con ramas solo en la acción se practica con la corteza quieta
            return 0.0
        if c == "siempre" or 0 < self.cuenta["pasos"] <= self.periodo_critico:
            return 1.0
        if c == "azar":
            return self.p_azar
        if c == "deficit" or E is None:
            return float(np.clip(necesidad, 0.0, 1.0))
        N = self._hambre(E)
        if "prevista" not in self.sin:
            N = max(N, self._hambre(E + self.tau * self.balance))
        if "energia" in self.sin:
            N = 0.0
        if c == "alostatica_sorpresa":
            N = min(1.0, N + self.kappa * self.error)
        elif c == "alostatica_informacion" and "informacion" not in self.sin:
            aprende = self.aprendiendo and "modo" not in self.sin
            N = max(N, 1.0 if aprende else min(1.0, self.kappa * self.error))
        return float(N)

    def resultado(self, simbolo: int, valido: bool, necesidad: float, E: float | None = None) -> None:
        """Llegó el símbolo que la presentación anterior debía anticipar (valido: la fuente es la
        misma); necesidad: hambre del momento; E: energía (interocepción)."""
        hubo = self._x_prev is not None and self.pendientes <= 0
        self._resultado(simbolo, valido, necesidad, E)
        if self.goteo and self._alarma:
            self._gotear(E)
        # para los grupos prospectivos (D): el símbolo de este paso y si su transición valía
        self._s_ant = int(simbolo)
        self._valido_ant = bool(valido) and hubo

    def _resultado(self, simbolo: int, valido: bool, necesidad: float, E: float | None = None) -> None:
        # con ramas, lo que pasó mientras dormía no juzga a la rama abierta: no decidió ella, y el gasto fue del sueño
        # tampoco lo que pasa mientras prueba sus actos (actos.py): no está haciendo lo que sabe
        tantea = self._tanteando
        dormia, self._durmio = self._durmio and self.ram is not None or tantea, False
        if self.suf is not None and E is not None and self._E_prev is not None and not dormia:
            antes = self._vigila
            b, s, y = self.precios      # lo que gastó en el paso anterior, que el mundo ya cobró
            # la sorpresa es la de g3: el error de anticipación reciente pasó al habitual
            self.suf.paso(E - self._E_prev, b + s * self._spk + y * self._syn,
                          self.error - self.error_lento > self.delta, E, self._desobedecio)
            self.cuenta["pasos_sabe"] = self.cuenta.get("pasos_sabe", 0) + int(self.sabe)
        else:
            antes = None
        turno = 0
        if self.rho > 0 and not tantea and E is not None and self._E_prev is not None:
            b, s, y = self.precios
            gasto = b + s * self._spk + y * self._syn
            da = E - self._E_prev + gasto           # lo que el mundo le dio o le quitó
            da = da if abs(da) > 0.01 * gasto else 0.0
            self.gana += self.a_sol * (max(da, 0.0) - self.gana)
            self.pierde += self.a_sol * (max(-da, 0.0) - self.pierde)
            if da != 0.0 and self._con_turnos():
                turno = self.ram.turnos.resultado(da > 0.0, self.pierde > self.gana, self.W_a.w, self.ram.R, self.ram.actual, self.ram.conocida())
        pasa = E is not None and self._E_prev is not None and E > self._E_prev
        self._hubo = 0
        if (self.consecuencia or self.suerte or self.rastro > 0 or self.pulso_por not in ("energia", "margen")) and not tantea and E is not None and self._E_prev is not None:
            # una consecuencia: el mundo dio o quitó bastante más que en un paso cualquiera
            b, s, y = self.precios
            gasto = b + s * self._spk + y * self._syn
            bien = E - self._E_prev + gasto > 0.0
            da = abs(E - self._E_prev + gasto)
            da = da if da > 0.01 * gasto else 0.0
            if da > 3.0 * self.comun:
                self._hubo = 1 if bien else -1
            # para saber si hay algo mejor, también cobró si la reserva quedó llena y recuperó lo de más de un paso: el pago se recorta en el tope, y cuanto menos gastó en llegar, menos
            # se nota haber llegado. Donde cada paso paga, lleno recupera justo un paso
            self._alta = max(self._alta, E)
            self._fin = self._hubo or int(bien and E >= self._alta and da > 1.5 * gasto)
            if self.busca is not None and self._fin:
                if self.busca.va and not bien:
                    self.ram.anota("busca falla")
                self.busca.termina(bien)
            self.t_bien += 1
            self.t_mal += 1
            self.fallo += (float(self._hubo < 0) - self.fallo) / self.tau
            self.fallo_max = max(self.fallo_max, self.fallo)
            if self.ram is not None:
                q = self.ram.cuenta
                q[0] += (float(self._hubo < 0) - q[0]) / self.tau
                q[1] = max(q[1], q[0])
                q[2] += (self.bien - q[2]) / self.tau
                q[3] = max(q[3], q[2])
            if self._hubo > 0:
                self.raro, self.t_bien = min(1.0, self.t_bien / self.tau), 0
            elif self._hubo < 0:
                self.raro, self.t_mal = min(1.0, self.t_mal / self.tau), 0
            pasa = self._hubo != 0 if self.consecuencia else pasa
            if self._ahorra:
                self._tramo += b + s * self._spk_actuar             # lo que gastó actuando, sin lo de aprender
                self.ram.practica.cobro = self._tramo if self._fin > 0 else None
                self.ram.practica.limpio = self._limpio
                self._tramo, self._limpio = (0.0, True) if self._fin else (self._tramo, self._limpio)
                self._sale = self._sale or self._fin != 0
            self.comun += (da - self.comun) / self.tau
        if self._hubo != 0 or (self.suf is not None and self.suf.fallo):
            self._desobedecio = False           # empieza otro intento
        self._spk = 0
        self._syn = turno
        c = self.cuenta
        if self.ram is not None and antes is not None and c["pasos"] > self.periodo_critico:
            n, otra = self.ram.paso(self.suf, antes, self._vigila)
            self._syn += n
            c["syn_ramas"] += n
            if self.hasta_ramas and self.sn is not None and self.ram.R:
                # desde la primera rama guardada, lo que hay que conservar está en las ramas: el sueño deja de hacer falta
                self.sn = self.hip = self.rest = None
                self._alarma = self.goteo = self.sueno_reposo = False
                self.pendientes = 0
            if self._ahorra and self.ram.practica.ensaya is not None:
                self._ensayar(self.ram.practica.ensaya)
                self.ram.practica.ensaya = None
            if otra:                    # las trazas eran de los pesos de la otra rama
                self.camino.clear()
                self._separar()
                self.W_a.eleg[...] = 0.0
                self.w_c.eleg[...] = 0.0
        elif dormia:
            n = self.ram.sostener()
            self._syn += n
            c["syn_ramas"] += n
        if self.suf is not None and self.suf.evidencia and self.pendientes <= 0:
            self._a_oscuras(E)
        c["pasos"] += 1
        c["necesidad"] += float(np.clip(necesidad, 0.0, 1.0))
        self._nec, self._E = necesidad, E
        self.ultimo_resultado = (int(simbolo), bool(valido))
        if E is not None:
            if self._E_prev is not None:
                if self.horizonte > 0:
                    self._mirar_lejos(pasa)
                self.balance += self.a_bal * ((E - self._E_prev) - self.balance)
                if self.suerte:
                    if self._pago is not None:          # el paso anterior no aprendió (dormía)
                        self._que_sabia(0.0)
                    self._pago = E - self._E_prev
                else:
                    if self.silencio:
                        self.potencia += self.a_bal * ((E - self._E_prev) ** 2 - self.potencia)
                    if self.sustento:
                        self.cobrado = min(self.g.E_eq, max(0.0, self.cobrado + (E - self._E_prev)))
            self._E_prev = E
            if self.bc is not None:
                # la señal de deuda: la necesidad de energía de g3, filtrada (la escala lenta de la leptina)
                bc = self.bc
                if not bc["fijo"]:
                    bc["m"] += bc["a"] * (max(self._hambre(E), self._hambre(E + self.tau * self.balance)) - bc["m"])
                self.red.umbral = bc["kappa"] * bc["m"]
                c["modo_bajo"] += bc["m"]
        if self.rd is not None:
            self._z_err = 0.0
            if self._refractario > 0:
                self._refractario -= 1
        if self.pendientes > 0:
            self._dormir_paso()
            return
        if self._alarma and not self.goteo and (self.sabe or not self.sueno_reposo) and self._rato_seguro(simbolo, valido, E):
            # sueño seguro: un rato de sueño, sin aprender del mundo en este paso
            self.pendientes = min(self.bloque, self.sn.vig.max_repasos - self._repasos_alarma)
            c["suenos"] += 1
            self._dormir_paso()
            return
        if valido and self._x_prev is not None:
            err = 1.0 - float(self.pred[int(simbolo)])
            if self.rd is not None:
                self._z_err = err / max(self._esc_err, 1e-3)
                self._esc_err += (err - self._esc_err) / self.rd["tau"]
            self.error += self.a_err * (err - self.error)
            self.error_lento += self.a_lento * (err - self.error_lento)
            dif = self.error - self.error_lento
            antes = self.aprendiendo
            if self.aprendiendo:
                self.aprendiendo = not (self.error < self.theta and abs(dif) < self.delta)
            else:
                self.aprendiendo = self.error > self.theta + self.delta or dif > self.delta
            c["modo_aprender"] += int(self.aprendiendo)
            if self.ph is not None:
                ph = self.ph
                rho = float(ph.novedad(ph.aumentar(self._x_prev[None]))[0])
                if ph.paso((not antes) and self.aprendiendo, rho):
                    # la captura fija las sinapsis de las neuronas laterales consolidadas
                    n = ph.capturar() * (self.red.sizes[0] + 1)
                    c["capturas"] += 1
                    c["syn_lateral"] += n
                    self._syn += n
        if not self.capas or not valido or self._x_prev is None:
            return
        c["validos"] += 1
        if self.sueno_reposo and self.sabe and self.sn.vig.vigilia(1):
            self._sondear()
        p = self.probabilidad_evento(necesidad, E)
        c["compuerta"] += p
        if p <= 0.0 or (p < 1.0 and self.azar_evento.random() >= p):
            return
        red = self.red
        if "reactivacion" in self.sin:
            e, s = self._e, 0
        else:
            e = red.forward(self._x_prev)
            s = self._spikes(e, "aprender")
        self._spk += s
        c["spk_aprender"] += s
        c["eventos"] += 1
        if self.sn is not None:
            g0 = getattr(self.hip, "guardados", 0)
            self.sn.vigilia(self._x_prev[None].astype(np.float64), np.array([int(simbolo)]))
            self._cobrar_hipocampo(g0)
            if self.rest is not None:
                self.hip.actividad(self.rest.actividad(e))
            self.hip.error_real([int(simbolo)], [1.0 - float(self.pred[int(simbolo)])])
        elif self.hip is not None:
            self.hip.observar(self._x_prev[None].astype(np.float64), np.array([int(simbolo)]))
            if self.presion.vigilia([1.0 - float(self.pred[int(simbolo)])]):
                self.pendientes = self.presion.dormir()
                if self.pendientes > 0:
                    c["suenos"] += 1
        L = red.L
        t1 = self._T[int(simbolo)]
        d2 = e2 = tr2 = None
        if self.gammas_p:
            # la anticipación de x_{t-1} (los grupos prospectivos sin error: su objetivo todavía no se
            # conoce) y, con un paso de retraso, los grupos prospectivos de x_{t-2}, con la predicción
            # fresca de x_{t-1} como continuación (TD en el dominio log-odds). x_{t-2} es la muestra del
            # evento del paso anterior: su actividad y su traza quedaron en la elegibilidad
            t1 = np.concatenate([t1, e[L][4:]]).astype(e[L].dtype)
            ev = self._ev_ant
            if ev is not None and ev[0] == c["pasos"] - 1 and self._valido_ant and self._s_ant >= 0:
                e2, tr2 = ev[1], ev[2]
                y2 = [e2[L][:4]]
                for k, gk in enumerate(self.gammas_p):
                    y2.append((1.0 - gk) * self._T[self._s_ant] + gk * e[L][4 + 4 * k:8 + 4 * k])
                d2 = red.deltas(e2, np.concatenate(y2).astype(e[L].dtype))
                c["eventos_prospectivos"] += 1
            self._ev_ant = (c["pasos"], e, {})
        if self.sig is not None:
            ev = self._ev_ant
            if ev is not None and ev[0] == c["pasos"] - 1 and self._valido_ant:
                e2, tr2 = ev[1], ev[2]
                d2, act, n = self.sig.llega(e2, e, self.resolucion)
                s = int(round(self.k_spk * act))
                self._spk += s
                self._syn += n
                c["spk_aprender"] += s
                c["spk_siguiente"] += s
                c["syn_red"] += n
                c["syn_siguiente"] += n
                c["eventos_siguiente"] += 1
            self._ev_ant = (c["pasos"], e, {})
        d = red.deltas(e, t1)
        ph = self.ph
        vm = self.vm
        cambio = 0.0
        for l in self.capas:
            if vm is not None and l in vm.circ:
                ci = vm.circ[l]
                s0, h0 = ci.spk_laterales, ci.syn_hebb
                Xp = vm.traza(l, vm.aumentar(e[l - 1][None]))
                u = (red.eta * np.outer(d[l], Xp[0])).astype(red.W[l].dtype)
                if self.gammas_p or self.sig is not None:
                    if d2 is not None and d2[l] is not None:
                        u = u + (red.eta * np.outer(d2[l], tr2[l])).astype(red.W[l].dtype)
                    self._ev_ant[2][l] = Xp[0]
                dW, db = u[:, :-1], u[:, -1]
                Xa = Xh = MX = None
                s1 = int(round(ci.spk_laterales - s0))
                self._spk += s1
                c["spk_aprender"] += s1
                c["spk_lateral"] += s1
                self._syn += ci.syn_hebb - h0
                c["syn_lateral"] += ci.syn_hebb - h0
            elif ph is None or not len(ph.circ[l].M):
                dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
                db = (red.eta * d[l]).astype(red.b[l].dtype)
                if d2 is not None and d2[l] is not None:
                    dW = dW + (red.eta * np.outer(d2[l], e2[l - 1])).astype(red.W[l].dtype)
                    db = db + (red.eta * d2[l]).astype(red.b[l].dtype)
                Xa = Xh = MX = None
            else:
                Xa = ph.aumentar(e[l - 1][None])
                Xh, MX = ph.circ[l].proyectar(Xa)
                u = (red.eta * np.outer(d[l], Xh[0])).astype(red.W[l].dtype)
                dW, db = u[:, :-1], u[:, -1]
            m = np.abs(dW) >= self.resolucion
            n = int(m.sum())
            if self.sn is not None:
                # cambio sináptico relativo de la capa (descriptivo: la presión de homeostasis sináptica)
                cambio += float(np.sqrt(((dW * m).astype(np.float64) ** 2).sum()) /
                                (np.sqrt((red.W[l].astype(np.float64) ** 2).sum()) + 1e-12))
            red.W[l] += dW * m
            if "sesgos" not in self.sin:
                red.b[l] += db
            if self.prof is not None:
                n += self._vuelta_aprende(l, dW * m)
            self._syn += n
            c["syn_red"] += n
            if ph is not None:
                ci = ph.circ[l]
                if Xa is None:
                    Xa = Xh = ph.aumentar(e[l - 1][None])
                s0, h0 = ci.spk_laterales, ci.syn_hebb
                ci.observar(Xa, Xh, MX, aprende=not self.aprendiendo)
                s1 = int(round(ci.spk_laterales - s0))
                self._spk += s1
                c["spk_aprender"] += s1
                c["spk_lateral"] += s1
                self._syn += ci.syn_hebb - h0
                c["syn_lateral"] += ci.syn_hebb - h0
        if self.sn is not None and not self.sueno_reposo and self.sn.vig.vigilia(1, cambio):
            self._sondear()

    def _sondear(self) -> None:
        """Sueño por necesidad (README 6.23): la sonda del olvido; si hace falta, se duerme ya, o en el próximo rato seguro."""
        c = self.cuenta
        c["sondas"] += 1
        if not self._alarma and self.sn.vig.sondear(self.hip, self._error_sonda):
            c["alarmas"] += 1
            self.sn.suenos += 1
            self._chequeo = 0
            if self.seguro:
                self._alarma = True
                self._repasos_alarma = 0
            else:
                c["suenos"] += 1
                self.pendientes = self.sn.vig.max_repasos

    def _cobrar_hipocampo(self, guardados_antes: int) -> None:
        """Lo que cuesta codificar un evento en el hipocampo de episodios (README 6.38): los spikes del giro dentado, con el conteo de la
        capa rala, y al guardar un episodio, una sinapsis por línea activa y por unidad del índice. Se lleva la cuenta siempre; se le
        cobra a la red con sueno = {..., "cobra_hipocampo": True}."""
        dg = getattr(self.hip, "dg", None)
        if dg is None:
            return
        s = int(round(self.k_spk * dg.k))
        y = (self.hip.guardados - guardados_antes) * (int(np.count_nonzero(self._x_prev)) + dg.k)
        self.hip_sin_cobrar["spk_giro"] += s
        self.hip_sin_cobrar["syn_guardar"] += y
        if self.cobra_hipocampo:
            self._spk += s
            self._syn += y
            self.cuenta["spk_aprender"] += s
            self.cuenta["syn_red"] += y

    def _a_oscuras(self, E: float | None) -> None:
        """Sin evidencia no se declara conforme (suficiencia.py): aprende aparte mientras no hay energía que contar, y al volver repone lo que estaba."""
        ram, otra = self.ram, False
        if E is None:
            self._E_prev = None                 # al volver, la energía no se compara con la de antes
            if ram is None:
                if self.suf.a_oscuras() and self.suf.cerrada:
                    self.suf.poner(False)
                return
            n, otra = ram.sin_energia(self.suf)
        elif ram is not None and ram.estaba is not None:
            n, otra = ram.con_energia(self.suf), True
        if otra:                                # las trazas eran de los pesos de la otra rama
            self._syn += n
            self.cuenta["syn_ramas"] += n
            self.camino.clear()
            self._separar()
            self.W_a.eleg[...] = 0.0
            self.w_c.eleg[...] = 0.0

    def _gotear(self, E: float | None) -> None:
        """Repasar sin dormir: con la alarma del olvido encendida, cada paso vivido repasa además unos episodios, hasta que la revisión da
        por reparado lo que la encendió. Los mismos repasos por paso, la misma revisión y el mismo tope que el sueño, sin dejar de percibir
        ni de actuar. Paga solo lo que sobra: repasos_por_paso con la reserva llena, y nada si el hambre llega a `reserva`.
        En 60 vidas de diseño, con 0.25 repasaba 2.6 veces lo que el sueño y acertaba 0.09 menos en las visitas a CartPole; con 0.05 no se nota."""
        hambre = 0.0 if E is None else self._hambre(E)
        vig = self.sn.vig
        m = min(int(self.repasos_por_paso * max(0.0, 1.0 - hambre / self.reserva)), vig.max_repasos - self._repasos_alarma)
        if m <= 0 or not self.capas or not self._repasar(m):
            return
        self.sn.repasos += m
        self._repasos_alarma += m
        self._chequeo += m
        tope = self._repasos_alarma >= vig.max_repasos
        if self._chequeo >= self.bloque or tope:
            self._chequeo = 0
            if vig.rechequear(self._error_sonda):
                self._alarma = False
            elif tope:
                vig.habituar()
                self._alarma = False

    def _rato_seguro(self, simbolo: int, valido: bool, E: float | None) -> bool:
        """Un rato seguro para dormir (README 6.26): la energía llena, ahora y la que trae el balance
        propio (la necesidad de energía de g3 en 0, como las neuronas de orexina, que con hambre
        mantienen la vigilia), y sin racha en juego: la última anticipación sobre una entrada válida
        no acertó, o no hay entrada válida que seguir."""
        if E is not None and max(self._hambre(E), self._hambre(E + self.tau * self.balance)) > 0.0:
            return False
        racha = valido and self._x_prev is not None and int(np.argmax(self.pred)) == int(simbolo)
        return not racha

    def _error_sonda(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sonda del sueño por necesidad: error de anticipación 1 - p(y) de la corteza sobre muestras
        generadas, sin plasticidad, con la normalización de la predicción. Sus spikes se cobran como
        aprender y se anotan en spk_sonda."""
        err = np.empty(len(y))
        for j, (x, t) in enumerate(zip(np.asarray(X, np.float32), y)):
            e = self.red.forward(x)
            s = self._spikes(e, "aprender")
            self._spk += s
            self.cuenta["spk_aprender"] += s
            self.cuenta["spk_sonda"] += s
            o = e[-1].astype(np.float64)
            err[j] = 1.0 - (o[int(t)] + self.eps_pred) / (o.sum() + 4 * self.eps_pred)
            if self.rest is not None and self.rest.sonda:
                err[j] += self.rest.distancia(e, self.hip.tocados[j:j + 1], self._lectura())[0]
        return err

    def _vuelta_aprende(self, l: int, dW: np.ndarray) -> int:
        n = self.prof.aprende(l, dW)
        self.cuenta["syn_vuelta"] += n
        return n

    def sinapsis_de_rama(self, donde: str = "toda") -> list[np.ndarray]:
        """El enganche para las ramas (recordar antes de aprender): los arreglos vivos, sin copia, que guarda y vuelve a poner cada rama.
        "accion": solo el actor y el crítico. La corteza, con su vuelta, es una sola para todas las ramas y la cuida el sueño, así que no
        se guarda. "toda": además la corteza; si la vuelta aprende, va con ella, porque una ida vieja con una vuelta nueva apunta mal."""
        if donde not in ("accion", "toda"):
            raise ValueError(f"donde {donde!r}: accion o toda")
        accion, marco = [self.W_a.w, self.w_c.w], self.ejes.de_cada_situacion() if self.marco_rama else []
        if donde == "accion":
            return accion + marco
        corteza = sinapsis_vivas(self.red) if self.prof is not None else [*self.red.W[1:], *self.red.b[1:]]
        return accion + corteza + (self.sig.sinapsis() if self.sig is not None else []) + marco

    def _lectura(self) -> np.ndarray | None:
        """Cuánto lee la acción a cada oculta, en la rama abierta y en las guardadas (restituir.py); None: todas por igual."""
        if self.rest.modo != "leidas":
            return None
        W = [self.W_a.w] + ([r.pesos[0] for r in self.ram.R] if self.ram is not None else [])
        return self.rest.lectura([w[:, self.n_entrada:] for w in W])

    @property
    def durmiendo(self) -> bool:
        return self.pendientes > 0

    def _dormir_paso(self) -> None:
        """Un paso de sueño: hasta repasos_por_paso muestras generadas por el hipocampo, con el
        símbolo de la asamblea como enseñanza del apical de salida y la misma plasticidad; sin
        entrada sensorial ni detectores. Los spikes y las sinapsis se cobran como aprender."""
        self._durmio = True
        self.cuenta["pasos_dormido"] += 1
        m = min(self.repasos_por_paso, self.pendientes)
        if not self._repasar(m):
            self.pendientes = 0
            return
        self._fin_de_rato(m)

    def _repasar(self, m: int) -> bool:
        """m episodios del hipocampo, con la misma plasticidad que la vigilia. Falso si no hay nada que repasar."""
        c = self.cuenta
        g = self.sn.generar(m) if self.sn is not None else self.hip.generar(m)
        if g is None:
            return False
        Xg, yg = g
        red = self.red
        errores = []
        rest, lee = self.rest, None
        if rest is not None:
            c["repasos_con_actividad"] = c.get("repasos_con_actividad", 0) + sum(ep.h is not None for ep in self.hip.elegidos)
            lee = self._lectura()
        for i, (x, y) in enumerate(zip(Xg.astype(np.float32), yg)):
            e = red.forward(x)
            sp = self._spikes(e, "aprender")
            o = e[-1].astype(np.float64)
            errores.append(1.0 - float((o[int(y)] + self.eps_pred) / (o.sum() + 4 * self.eps_pred)))
            d = red.deltas(e, self._T[int(y)])
            if rest is not None:
                ep = self.hip.elegidos[i:i + 1]
                if rest.sonda:
                    errores[-1] += float(rest.distancia(e, ep, lee)[0])
                d = rest.deltas(d, e, ep, lee)
            n_syn = 0
            for l in self.capas:
                dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
                db = (red.eta * d[l]).astype(red.b[l].dtype)
                vm = getattr(self, "vm", None)
                if vm is not None and l in vm.circ:
                    # la traza de la velocidad por modo, sin actualizar sus estadísticas: dormida, la
                    # red no observa. Los spikes laterales de la traza se cobran
                    s0 = vm.spk_sin_observar
                    Xp = vm.traza(l, vm.aumentar(e[l - 1][None]), observar=False)
                    s1 = int(round(vm.spk_sin_observar - s0))
                    sp += s1
                    c["spk_lateral"] += s1
                    u = (red.eta * np.outer(d[l], Xp[0])).astype(red.W[l].dtype)
                    dW, db = u[:, :-1], u[:, -1]
                elif self.ph is not None and len(self.ph.circ[l].M):
                    Xh, _ = self.ph.circ[l].proyectar(self.ph.aumentar(e[l - 1][None]))
                    u = (red.eta * np.outer(d[l], Xh[0])).astype(red.W[l].dtype)
                    dW, db = u[:, :-1], u[:, -1]
                mk = np.abs(dW) >= self.resolucion
                n_syn += int(mk.sum())
                red.W[l] += dW * mk
                if "sesgos" not in self.sin:
                    red.b[l] += db
                if self.prof is not None:
                    n_syn += self._vuelta_aprende(l, dW * mk)
            self._spk += sp
            self._syn += n_syn
            c["spk_aprender"] += sp
            c["syn_red"] += n_syn
            c["spk_sueno"] += sp
            c["syn_sueno"] += n_syn
        self.hip.repaso_error(errores)
        c["repasos"] += m
        return True

    def _fin_de_rato(self, m: int) -> None:
        self.pendientes -= m
        if self.sn is not None and self.seguro:
            # fin de un rato: rechequeo; la alarma sigue si el olvido no bajó a theta_off
            self.sn.repasos += m
            self._repasos_alarma += m
            vig = self.sn.vig
            if self.pendientes <= 0:
                if vig.rechequear(self._error_sonda):
                    self._alarma = False
                elif self._repasos_alarma >= vig.max_repasos:
                    vig.habituar()
                    self._alarma = False
        elif self.sn is not None:
            self.sn.repasos += m
            vig = self.sn.vig
            self._chequeo += m
            if self.pendientes <= 0:
                # tope de repasos: si la necesidad sigue en el nivel de disparo, se habitúa
                vig.rechequear(self._error_sonda)
                vig.habituar()
            elif self._chequeo >= vig.chequeo:
                self._chequeo = 0
                if vig.rechequear(self._error_sonda):
                    self.pendientes = 0    # histéresis: la necesidad bajó a theta_off
        if self.pendientes <= 0:
            self.pendientes = 0
            self._x_prev = None        # al despertar, la percepción anterior al sueño no se enseña

    # ------------------------------------------------------------------ interfaz
    def _spikes(self, e, donde: str | None = None) -> int:
        """Spikes de una propagación: ocultas y salida, y las unidades activas de la capa rala (e[0]
        es su código cuando hay capa rala), que se anotan también aparte en spk_rala_<donde>."""
        s = float(sum(x.sum() for x in e[1:]))
        if self.capa_rala is not None and donde is not None:
            r = float(e[0].sum())
            self.cuenta[f"spk_rala_{donde}"] += self.k_spk * r
            s += r
        return int(round(self.k_spk * s))

    def prediccion(self) -> np.ndarray:
        return self.pred

    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float:
        if self.pendientes > 0:          # dormida: sin percepción
            self._x_prev = None
            self._z_marco = None
            if self.ejes is not None:
                self.ejes.olvidar_paso()
            if self.w_des > 0 or self.w_exp > 0:
                self._v_des = None       # al despertar, lo de antes del sueño no se compara con lo de ahora
                self.delta_u = 0.0
            return self.valor
        xr = np.clip(np.asarray(x, np.float32)[self.sentidos], 0.0, 1.0)
        if self.conteo is not None:
            # hipótesis C: novedad del percepto antes de habituar; cada línea activa se habitúa
            a = xr.astype(np.float64)
            sa = float(a.sum())
            self.novedad = float((a / np.sqrt(1.0 + self.conteo)).sum() / sa) if sa > 0 else 0.0
            self.conteo += a
            n = int(np.count_nonzero(a))
            self._syn += n
            self.cuenta["syn_novedad"] += n
            self.cuenta["novedad"] += self.novedad
        if self.w_des > 0 or self.w_exp > 0:
            self._conocer(xr)
        if self.ram is not None:
            self._ve = xr[:self.ram.ojo]
        if self.ejes is not None:
            n = self.ejes.ver(xr, self._a_prev, self.plasticidad != "congelada", self.marco_rama and self.sabe)
            self.lugar = self.ejes.lugar
            self._syn += n
            self.cuenta["syn_marco"] = self.cuenta.get("syn_marco", 0.0) + n
            if self.ram is not None and self.ram.actos is not None:
                m = self.ram.actos
                m.ahora(self.suf.cerrada, self.ram.prueba or not self.ram.suelta)
                tanteaba = m.tanteo is not None
                for v, c, peso in self.ejes.efectos if not (self.ram.termina and self.suf.sin_cobrar == 0.0) else ():
                    self._mis_actos(m, v, c, peso)
                if m.tanteo is not None and not tanteaba:
                    self.ram.anota("tantea")
        elif self.k_marco > 0:
            self._ubicar(xr)
        if self.capa_rala is not None:
            xr = self.capa_rala(xr)
        if self.ram is not None:
            if self.ram.nunca_visto:
                self.ram.suele(self.intervalo)
            n = self.ram.ver(xr)
            self._syn += n
            self.cuenta["syn_ramas"] += n
            if self.ram.mantiene:
                n = self.ram.caso(x)
                self._syn += n
                self.cuenta["syn_ramas"] += n
        e = self.red.forward(xr)
        self._e = e
        s = self._spikes(e, "percibir")
        self._spk += s
        self._spk_actuar = s
        self.cuenta["spk_percibir"] += s
        self._x_prev = xr
        if self.rest is not None and self.sabe and not (self.ram is not None and self.ram.prueba):
            self.hip.renovar(xr[None], self.rest.actividad(e))      # en reposo: la actividad que lee lo que alcanza
        y = e[-1][:4].astype(np.float64)
        self.pred = (y + self.eps_pred) / (y.sum() + 4 * self.eps_pred)
        h = np.concatenate([e[l] for l in range(1, self.red.L)]).astype(np.float64)
        if self.mira is not None:
            x = np.asarray(x) * self.mira
        xn = x / (np.linalg.norm(x) + 1e-9)
        self.h = h
        self.phi = np.concatenate([3.0 * xn, self.escala_rasgos * h])
        if self.k_ant > 0:
            q = self.pred
            if self._salida0 is not None:       # control: lo que diría una salida que nunca aprendió
                z = (1.0 / (1.0 + np.exp(-(self.red.gain * (self._salida0[:4] @ e[-2]) - 2.0)))).astype(e[-1].dtype).astype(np.float64)
                q = (z + self.eps_pred) / (z.sum() + 4 * self.eps_pred)
            if self.ant_verdad:                 # control: el símbolo que acaba de llegar, sin corteza
                y_, hay = self.ultimo_resultado
                q = np.eye(4)[y_] if hay else np.full(4, 0.25)
            self.phi = np.concatenate([self.phi, self.k_ant * (q - 0.25)])
        if self.k_marco > 0:
            self.phi = np.concatenate([self.phi, self.k_marco * self.lugar])
        self._V_ant = self.valor
        self.valor = float(self.w_c.w[0] @ self.phi)
        if self._sale and self._ahorra:                     # lo primero que ve después de cobrar o fallar
            self._sale, self.ram.practica.salida = False, situacion(self._ve)
        return self.valor

    def _ubicar(self, xr: np.ndarray) -> None:
        """El marco propio: ajusta la coordenada de las líneas que cambiaron con el último acto y deja en `lugar` dónde está."""
        z = (xr[:self.n_marco] > 0).astype(np.float64)
        n = float(z.sum())
        if n == 0.0:
            self._z_marco, self.lugar = None, np.zeros(3)
            return
        if self.marco_ajeno:
            self._ubicar_ajeno(z)
            return
        z = z / n
        if self._z_marco is not None and self.plasticidad != "congelada":
            dz = z - self._z_marco
            q = float(dz @ dz)
            if q > 0.0:
                d = (self.eta_marco * ((self._a_prev - 1.0) - float(dz @ self.w_marco)) / q) * dz
                m = (np.abs(d) >= self.resolucion) & (not self.marco_azar)
                self.w_marco += d * m
                self.n_visto += dz != 0.0
                k = int(m.sum())
                self._syn += k
                self.cuenta["syn_marco"] = self.cuenta.get("syn_marco", 0.0) + k
        self._z_marco = z
        c = float(np.clip(float(z @ self.w_marco), -1.0, 1.0))
        f = float(z @ (self.n_visto / (self.n_visto + 5.0)))         # cuánto conoce lo que ve
        self.lugar = f * (np.array([max(-c, 0.0), 1.0 - abs(c), max(c, 0.0)]) - 1.0 / 3.0)

    def _decide_rama(self, r, casos) -> np.ndarray:
        """Qué haría una rama guardada en cada caso, sin abrirla: la probabilidad de cada acto a la temperatura del genoma. La corteza es la
        suya, o la de todas si las ramas son solo de la acción. Se cobra como percibir."""
        red, W, b = self.red, self.red.W, self.red.b
        if not self.ram_accion:
            L = red.L
            red.W, red.b = [None, *r.pesos[2:2 + L]], [None, *r.pesos[2 + L:2 + 2 * L]]
        P = []
        for u in casos:
            x = u / 255.0
            xr = np.clip(x.astype(np.float32)[self.sentidos], 0.0, 1.0)
            e = red.forward(xr if self.capa_rala is None else self.capa_rala(xr))
            s = self._spikes(e, "percibir")
            self._spk += s
            self.cuenta["spk_percibir"] += s
            h = np.concatenate([e[l] for l in range(1, red.L)]).astype(np.float64)
            z = r.pesos[0] @ np.concatenate([3.0 * x / (np.linalg.norm(x) + 1e-9), self.escala_rasgos * h]) / self.g.temperatura
            z = np.exp(z - z.max())
            P.append(z / z.sum())
        red.W, red.b = W, b
        return np.array(P)

    def _ubicar_ajeno(self, z: np.ndarray) -> None:
        """El marco con una sola línea por vez: la que más cambia por su cuenta."""
        antes, res, k = self._z_marco, self.resolucion, 0
        aprende = antes is not None and self.plasticidad != "congelada"
        if aprende:
            S, vino = self.A_marco[self._a_prev], np.flatnonzero(antes)
            for q in np.flatnonzero((z > 0) & (antes == 0)):
                self.ajeno[q] += self.a_lento * ((1.0 - float(S[vino, q].max())) - self.ajeno[q])
                self.cambia[q] += self.a_lento * (1.0 - self.cambia[q])
                lugares = ~self.juntas[q]
                lugares[q] = True
                for v in vino:
                    d = -self.eta_marco * S[v]
                    d[q] += self.eta_marco
                    m = (np.abs(d) >= res) & lugares
                    S[v] += d * m
                    k += int(m.sum())
        on = np.flatnonzero(z)
        if self.plasticidad != "congelada":
            k += int((~self.juntas[np.ix_(on, on)]).sum())
            self.juntas[np.ix_(on, on)] = True
        i, mejor, j = int(on[0]), -1.0, self._gana_marco
        for q in on:
            misma = (~self.juntas[q]).astype(np.float64)        # los otros lugares de la misma cosa, y ella
            misma[q] = 1.0
            u = float(misma @ self.ajeno) / max(float(misma @ self.cambia), 1e-12)
            if u > mejor:
                i, mejor = int(q), u
        if aprende and j is not None and z[j] == 0.0 and antes[i] == 0.0:
            d = 0.5 * self.eta_marco * ((self._a_prev - 1.0) - (self.w_marco[i] - self.w_marco[j]))
            if abs(d) >= res:
                self.w_marco[i] += d
                self.w_marco[j] -= d
                k += 2
            self.n_visto[i] += 1.0
            self.n_visto[j] += 1.0
        if k:
            self._syn += k
            self.cuenta["syn_marco"] = self.cuenta.get("syn_marco", 0.0) + k
        self._z_marco, self._gana_marco = z, i
        c = float(np.clip(self.w_marco[i], -1.0, 1.0))
        f = float(self.n_visto[i] / (self.n_visto[i] + 5.0))
        self.lugar = f * (np.array([max(-c, 0.0), 1.0 - abs(c), max(c, 0.0)]) - 1.0 / 3.0)

    def _conocer(self, xr: np.ndarray) -> None:
        """Un paso del crítico de lo desconocido: el TD con premio 0 de la transición que acaba de llegar, y la
        traza de la percepción nueva. Deja en delta_u el cambio de lo que queda por conocer."""
        g = self.g
        z = xr.astype(np.float64)
        z /= max(float(z.sum()), 1e-9)
        if self._v_des is not None:
            self.delta_u = self.gamma * float(z @ self.u_des) - self._v_des
            if self.plasticidad != "congelada":
                d = (g.eta_critico * self.delta_u / self._p_des) * self.e_des
                m = np.abs(d) >= self.resolucion
                n = int(m.sum())
                self.u_des = np.clip(self.u_des + d * m, 0.0, 1.0)
                self._syn += n
                self.cuenta["syn_desconocido"] += n
        self.e_des = self.gamma * g.lam * self.e_des + z
        self._p_des = max(float(z @ z), 1e-9)
        self._v_des = float(z @ self.u_des)
        self.cuenta["delta_u_abs"] += abs(self.delta_u)
        self.cuenta["valor_desconocido"] += self._v_des

    def _aprender_a_explorar(self, ganancia: float) -> None:
        """Las preferencias de explorar: se olvidan en tau_explorar pasos y aprenden con delta_u, con la regla y la
        elegibilidad del actor. No tocan al actor ni al crítico de la vida."""
        d = -self.W_x / self.tau_exp
        du = float(np.clip(self.w_exp * self.delta_u, -5.0, 5.0))
        d += self.g.eta_actor * ganancia * du / (1.0 + float(self.phi @ self.phi)) * self.W_a.eleg
        m = np.abs(d) >= self.resolucion
        n = int(m.sum())
        self.W_x += d * m
        self._syn += n
        self.cuenta["syn_explorar"] += n

    def _mirar_lejos(self, cobro: bool) -> None:
        """El horizonte sale de su experiencia: los pasos que pasan de un cobro al siguiente (media de los últimos, o los que ya
        lleva esperando si son más), por `horizonte`. Nunca menos que el del genoma ni más que tau, la memoria de su balance."""
        self.t_cobro += 1
        if cobro:
            self.intervalo += (self.t_cobro - self.intervalo) * (0.1 if self.intervalo > 0 else 1.0)
            self.t_cobro = 0
        H = self.horizonte * max(self.intervalo, float(self.t_cobro))
        self.gamma = max(self.g.gamma, 1.0 - 1.0 / min(max(H, 1.0), self.tau))

    def _que_sabia(self, f: float) -> None:
        """La cuenta de lo que la red sabe conseguir: de lo que acaba de pasar, saca la parte f que no esperaba."""
        d, self._pago = self._pago * (1.0 - f), None
        self.bal_exp += self.a_bal * (d - self.bal_exp)
        self.potencia += self.a_bal * (d * d - self.potencia)
        self.cobrado = min(self.g.E_eq, max(0.0, self.cobrado + d))

    def _repasar_camino(self, ganancia: float) -> None:
        """Hacia atrás desde el cobro: lo que siguió a cada paso del camino, descontado, contra lo que el crítico le daba. Donde salió
        mejor de lo que creía, el crítico y el actor aprenden con `rastro` veces su paso. Se pagan los spikes y las sinapsis."""
        g, G, n, spk = self.g, self.valor, 0, 0.0
        paso = self.rastro * (1.0 if self.rastro_siempre else self.raro)
        V, lam = self.valor, self.rastro_lam
        for phi, a, r, w_exp in reversed(self.camino):
            G = r + self.gamma * ((1.0 - lam) * V + lam * G)
            V = float(self.w_c.w[0] @ phi)
            if self._hubo < 0:
                w_exp = 1.0             # lo malo que pasa casi nunca es de exploración: lo hizo el actor
            if w_exp < 0.01:
                continue
            spk += float(phi[self.n_entrada:self.n_entrada + len(self.h)].sum())
            adv = float(np.clip(G - float(self.w_c.w[0] @ phi), -self.recorte, self.recorte))
            if adv * self._hubo <= 0.0:         # de lo bueno, lo que salió mejor de lo que creía; de lo malo, lo que salió peor
                continue
            z = (self.W_a.w @ phi) / self._temp
            p = np.exp(z - z.max())
            p /= p.sum()
            k = paso * w_exp * ganancia * adv / (1.0 + float(phi @ phi))
            # alejarse de un acto no tiene freno propio, como lo tiene acercarse: responde en la medida en que todavía lo elegiría
            k_a = k * p[a] if self._hubo < 0 else k
            dir_ = -p
            dir_[a] += 1.0
            for w, d in ((self.w_c.w, (g.eta_critico * k * phi)[None]), (self.W_a.w, g.eta_actor * k_a * np.outer(dir_, phi))):
                m = np.abs(d) >= self.resolucion
                w += d * m
                n += int(m.sum())
        self._spk += self.k_spk * spk
        self._syn += n
        self.cuenta["spk_aprender"] += self.k_spk * spk
        self.cuenta["syn_lectura"] += n
        self.cuenta["repasos_camino"] = self.cuenta.get("repasos_camino", 0) + 1

    @property
    def _le_sobra(self) -> bool:
        """Lo que sabe alcanza, también si lo está practicando con la original guardada, y casi no tiene hambre: puede buscar algo mejor. Si es para
        ahorrar, hace falta además saber cuánto le cuesta desde donde salió: si no, no sabría que lo que encontró es mejor."""
        return (self._vigila and self.plasticidad != "congelada" and not self.ram.prueba and self._E is not None and self._hambre(self._E) <= 0.05
                and (not self._ahorra or self.ram.practica.sabe_cuanto(self.ram.actual)))

    @property
    def _ahorra(self) -> bool:
        """Lleva cuánto gasta para cobrar (practica.py, ahorra)."""
        return self.ram is not None and self.ram.practica is not None and self.ram.practica.ahorra

    def _ensayar(self, tope: float) -> None:
        """Repasa lo que acaba de hacer hasta que lo elegiría (practica.py, ahorra). Se paga como el repaso del camino."""
        g, n, spk = self.g, 0, 0.0
        P = [(phi, a) for phi, a, _, _ in self.camino]
        for _ in range(int(self.tau)):
            suma = 0.0
            for phi, a in P:
                z = (self.W_a.w @ phi) / self._temp
                p = np.exp(z - z.max())
                p /= p.sum()
                suma += float(p[a])
                spk += float(phi[self.n_entrada:self.n_entrada + len(self.h)].sum())
                dir_ = -p
                dir_[a] += 1.0
                d = g.eta_actor * self.rastro / (1.0 + float(phi @ phi)) * np.outer(dir_, phi)
                m = np.abs(d) >= self.resolucion
                self.W_a.w += d * m
                n += int(m.sum())
            if suma >= 0.5 * len(P) or self.precios[1] * self.k_spk * spk + self.precios[2] * n >= tope:
                break
        self._spk += self.k_spk * spk
        self._syn += n
        self.cuenta["spk_aprender"] += self.k_spk * spk
        self.cuenta["syn_lectura"] += n
        self.cuenta["ensayos"] = self.cuenta.get("ensayos", 0) + 1

    def _necesidad_explorar(self) -> float:
        """Cuánto explorar ahora, en [0, 1]. Hoy hay un solo motivo, la necesidad: la energía baja y, con silencio, nada de
        lo que pasa enseña. Si lo que sabe alcanza, es 0: no explorar no mata. Otro motivo (README 2.5, regla 10: por
        gusto, con reserva de sobra) entraría acá, sin tocar lo demás."""
        if self.sabe:
            return 0.0
        bal = self.bal_exp if self.suerte else self.balance
        n_exp = float(np.clip(-self.tau * bal / self.g.E_eq, 0.0, 1.0))
        if self.silencio:
            S = bal ** 2 / self.potencia if self.potencia > 0 else 0.0
            self.cuenta["silencio"] = self.cuenta.get("silencio", 0.0) + S
            n_exp *= S
        if self.sustento and self.cobrado > 0.0:
            n_exp = 0.0
        return n_exp

    def _sesgo_explorar(self) -> np.ndarray:
        n_exp = self._n_exp = self._necesidad_explorar()
        b = n_exp * (self.W_x @ self.phi)
        self.sesgo_exp = b - b.mean()
        self.cuenta["necesidad_explorar"] += n_exp
        self.cuenta["sesgo_explorar"] += float(np.abs(self.sesgo_exp).max())
        return self.sesgo_exp

    def _aplicar(self, M: _Plastica, d: np.ndarray):
        if self.plasticidad == "congelada":
            return
        m = np.abs(d) >= self.resolucion
        n = int(m.sum())
        if n:
            M.w += d * m
            self._syn += n
            self.cuenta["syn_lectura"] += n

    def _soltar(self, norma: float) -> None:
        """Mientras pierde más de lo que gana y anticipa bien, las preferencias por los actos en lo que percibe se achican."""
        F = (self.pierde - self.gana) / (self.pierde + self.gana) if self.pierde > self.gana else 0.0
        if self.sol_por == "anticipo":
            A = max(0.0, 1.0 - self.error / 0.75)
        elif self.sol_por == "critico":
            A = max(0.0, 1.0 - self.err2 / self.pre2) if self.pre2 > 0.0 else 0.0
        else:
            A = 1.0
        c = self.rho * F * A / norma
        self.cuenta["soltar"] = self.cuenta.get("soltar", 0.0) + c * norma
        if c > 0.0:
            l = self.W_a.w @ self.phi
            self._aplicar(self.W_a, np.outer(l - l.mean(), self.phi) * -c)

    def ganancia_accion(self, delta: float) -> float:
        """Compuerta de la acción (README 6.23): la ganancia G en [0, 1] de la plasticidad del actor y
        del crítico, sujeta a la necesidad como la de la corteza (g3). Necesidad de información: el
        error de TD es una sorpresa si delta^2 > umbral v, con v la media lenta de delta^2 (la
        incertidumbre esperada; Yu y Dayan 2005); n cuenta los pasos desde la última sorpresa y la
        incertidumbre relativa n0 / (n0 + n) decae como en el filtro de Kalman de un mundo estable
        (el delta-rule bayesiano reducido de Nassar et al. 2010). Necesidad de energía: la de g3,
        max(hambre(E), hambre(E + tau b)). G = max(las dos); abierta del todo en el período crítico.
        Local: solo el error de TD, la energía y el balance propios; ningún aviso de tarea."""
        ca = self.ca
        d2 = delta * delta
        sorpresa = d2 > ca["umbral"] * ca["v"]
        ca["v"] += ca["a"] * (d2 - ca["v"])
        ca["n"] = 0.0 if sorpresa else ca["n"] + 1.0
        if 0 < self.cuenta["pasos"] <= self.periodo_critico:
            G = 1.0
        else:
            G = ca["n0"] / (ca["n0"] + ca["n"])
            E = self._E_prev
            if E is not None:
                G = max(G, self._hambre(E), self._hambre(E + self.tau * self.balance))
        ca["G"] = G
        c = self.cuenta
        c["ganancia_accion"] += G
        c["sorpresas_accion"] += int(sorpresa)
        c["pasos_accion"] += 1
        return G

    @property
    def _tanteando(self) -> bool:
        """Está probando a propósito qué hacen sus actos (actos.py)."""
        return self.ram is not None and self.ram.actos is not None and self.ram.actos.tanteo is not None

    def aprender(self, delta: float, ganancia: float) -> None:
        if self._tanteando:
            self.camino.clear()
            self.W_a.eleg[...] = 0.0
            self.w_c.eleg[...] = 0.0
            return
        if self.sol_por == "critico" and self.rho > 0:
            ant, self._v_ant = self._v_ant, self.valor
            if ant is not None and self.pendientes <= 0:
                r = float(delta) - self.gamma * self.valor + ant
                self.err2 += self.a_sol * (float(delta) ** 2 - self.err2)
                self.pre2 += self.a_sol * (r ** 2 - self.pre2)
        if self.pendientes > 0:          # dormida: el actor y el crítico no aprenden
            return
        if self.sabe:                    # en reposo no se repasa ningún camino
            if not self._ahorra or self._hubo:
                self.camino.clear()
        elif self.suerte or self.media or self.rastro > 0:
            r = float(delta) - self.gamma * self.valor + self._V_ant
            if self.media:
                antes = self.r_media
                self.r_media += (r - antes) / self.tau
                delta, r = delta - antes, r - antes
            f = float(np.clip(delta / r, 0.0, 1.0)) if r > 0.0 else 0.0         # la parte del premio que no esperaba
            if self._pago is not None:
                self._que_sabia(f * self.raro if self._hubo > 0 else 0.0)
            self._aprender(delta, ganancia)
            if self.rastro > 0 and self.camino:
                self.camino[-1][2] = r
                mal = self.rastro_malo and self._hubo < 0 and r < 0.0 and delta / r > 0.5
                if (f > 0.5 and self._hubo > 0 or mal) and self.raro > 0.05 and self.plasticidad != "congelada":
                    self._repasar_camino(ganancia)
                if self._hubo:            # lo de antes de una consecuencia no es el camino a la que sigue
                    self.camino.clear()
            return
        self._aprender(delta, ganancia)

    def _aprender(self, delta: float, ganancia: float) -> None:
        if self.sabe:                    # lo que sabe alcanza: el actor y el crítico no aprenden; a lo sumo, se guarda
            if self.cadena_reposo and self.plasticidad != "congelada":
                n = sum(cad.paso(w) for w, cad in self.cadenas)
                self._syn += n
                self.cuenta["syn_consolidar"] += n
            return
        g = self.g
        if self.cadenas and self.cadena_reposo:
            ganancia = ganancia * self.tasa_accion
        elif self.cadenas and self.plasticidad != "congelada":
            n = sum(cad.paso(w) for w, cad in self.cadenas)
            self._syn += n
            self.cuenta["syn_consolidar"] += n
            ganancia = ganancia * self.tasa_accion
            if self.cadenas[0][1].t % 1000 == 0:
                # cambio total del actor y del crítico (descriptivo): suma de |W(t + 1000) - W(t)|
                for x, w in zip(self._ancla, (self.W_a.w, self.w_c.w)):
                    self.cuenta["recorrido_accion"] += float(np.linalg.norm(w - x))
                    x[:] = w
        if self.w_cur > 0:
            # hipótesis C: el premio intrínseco por la novedad del percepto, por necesidad
            n_exp = float(np.clip(-self.tau * self.balance / self.g.E_eq, 0.0, 1.0))
            self.r_int = self.w_cur * n_exp * self.novedad
            delta = float(delta) + self.r_int
            self.cuenta["r_int"] += self.r_int
            self.cuenta["necesidad_explorar"] += n_exp
        d_u = 0.0
        if self.w_des > 0:
            # el valor de lo desconocido, por necesidad: solo lo lee el actor
            n_exp = float(np.clip(-self.tau * self.balance / self.g.E_eq, 0.0, 1.0))
            d_u = self.w_des * n_exp * self.delta_u
            self.r_int = d_u
            self.cuenta["r_int"] += d_u
            self.cuenta["necesidad_explorar"] += n_exp
        delta_actor = float(np.clip(float(delta) + d_u, -self.recorte, self.recorte))
        delta = float(np.clip(delta, -self.recorte, self.recorte))
        if self.w_exp > 0 and self.plasticidad != "congelada":
            self._aprender_a_explorar(ganancia)
        if self.rd is not None:
            ad = abs(delta)
            if self._esc_delta is None:
                self._esc_delta = ad if ad > 0 else None
                self._z_delta = 0.0
            else:
                self._z_delta = ad / max(self._esc_delta, 1e-12)
                self._esc_delta += (ad - self._esc_delta) / self.rd["tau"]
        if delta == 0.0 and delta_actor == 0.0:
            return
        if self.ca is not None:
            ganancia = ganancia * self.ganancia_accion(delta)
        norma = 1.0 + float(self.phi @ self.phi)
        if "norma_paso" in self.sin:
            norma = self._norma0 = self._norma0 or norma
        k = ganancia * delta / norma
        self._aplicar(self.w_c, g.eta_critico * k * self.w_c.eleg)
        k_a = k if d_u == 0.0 else ganancia * delta_actor / norma
        self._aplicar(self.W_a, g.eta_actor * k_a * self.W_a.eleg)
        if self.rho > 0:
            if self.ram is None or self.ram.suelta:       # con ramas, solo lo que todavía aprende: nunca una que ya alcanza
                self._soltar(norma)
        if self.capas_tf and self.plasticidad != "congelada":
            p = self.probabilidad_evento(self._nec, self._E)
            if p >= 1.0 or (p > 0.0 and self.azar_tf.random() < p):
                self._tercer_factor(k, {l: self.E_tf[l] for l in self.capas_tf})

    def _tercer_factor(self, k: float, elig: dict) -> int:
        """Cambio de las sinapsis ocultas por el error de TD: eta_tf k e, con la elegibilidad e de cada
        sinapsis (README 6.25, H2). Devuelve las sinapsis cambiadas, que se cobran."""
        red = self.red
        n_tot = 0
        for l in self.capas_tf:
            u = (self.tf * k * elig[l]).astype(red.W[l].dtype)
            dW, db = u[:, :-1], u[:, -1]
            m = np.abs(dW) >= self.resolucion
            n = int(m.sum())
            red.W[l] += dW * m
            red.b[l] += db
            n_tot += n
        self._syn += n_tot
        self.cuenta["syn_red"] += n_tot
        self.cuenta["syn_tf"] += n_tot
        self.cuenta["eventos_tf"] += 1
        return n_tot

    def _psi_tf(self, e, oh: np.ndarray, pi: np.ndarray) -> dict:
        """psi ⊗ pre de cada capa oculta: la etiqueta de la sinapsis que deja el acto elegido, por la
        retroalimentación fija al azar desde el actor (a - pi) y el crítico, compuerta f'(e_post)."""
        out = {}
        for l in self.capas_tf:
            el = e[l].astype(np.float64)
            psi = self.red.gain * el * (1.0 - el) * (self.B_tf[l] @ (oh - pi) + self.b_tf[l])
            pre = np.append(e[l - 1].astype(np.float64), 1.0)
            out[l] = np.outer(psi, pre)
        return out

    def _mis_actos(self, m: Actos, v: int, c: int, peso: float) -> None:
        """Si sus actos cambiaron, usa para cada cosa el que ahora la hace, y el marco vuelve a ser el de siempre. Si se desmiente, todo queda como estaba."""
        if m.vive(v, m.hizo, c, peso):
            if m.cambio:
                self.ram.anduvo(m.prueba[0])
            if m.cambio and (self.ram.cuerpo or self.ram.origen or self.ram.mapas):
                self.suf.A = 0.0            # los fallos de antes eran de los actos
            if m.cambio:
                m.W_antes = self.ejes.W.copy()
                self.ejes.W[...] = self.ejes.lenta
            else:
                self.ejes.W[...] = m.W_antes
            self.ram.anota("actos")

    def que_hace(self, a: int) -> int:
        """El acto que ahora hace lo que quiere (actos.py)."""
        if self.ram is None or self.ram.actos is None:
            return a
        self.ram.actos.hizo = self.ram.actos.mapa[a]
        return self.ram.actos.hizo

    def _separar(self) -> None:
        if self.ram.separa and self.ejes is not None:
            self.ejes.otra_situacion()

    def _con_turnos(self) -> bool:
        """¿Prueba por turnos? Solo en la rama que todavía aprende (turnos.py)."""
        r = self.ram
        return r is not None and r.turnos is not None and r.suelta and not r.prueba and not self.sabe

    def actuar(self, sesgo: np.ndarray, temperatura: float) -> int:
        if self.pendientes > 0:          # dormida: el acto de reposo, sin trazas de elegibilidad
            return self._a_prev if self.accion_reposo is None else int(self.accion_reposo)
        g = self.g
        if self.pulso < 1.0:            # probar es para cuando pierde energía; si no, hace lo que sabe
            falta = float(np.clip(-self.tau * self.balance / g.E_eq, 0.0, 1.0))
            if self.pulso_por in ("fallo", "ambos"):
                f = self.fallo / self.fallo_max if self.fallo_max > 0.0 else 1.0
                falta = f if self.pulso_por == "fallo" else max(f, falta)
            elif self.pulso_por not in ("energia", "margen"):
                f, peor, b, mejor = (self.fallo, self.fallo_max, 0.0, 0.0) if self.ram is None else self.ram.cuenta
                falta = f / peor if peor > 0.0 and (self.pulso_por != "sabe" or self._vigila) else 1.0
                if self.pulso_por in ("rama_evi", "rama_dos") and mejor > 0.0:
                    falta = max(falta, 1.0 - b / mejor)
                if self.pulso_por in ("rama_nec", "rama_dos") and self._E is not None:
                    falta = max(falta, self._hambre(self._E), self._hambre(self._E + self.tau * self.balance))
            elif self.pulso_por == "margen":
                falta = 1.0 - self.confianza
            temperatura = temperatura * (self.pulso + (1.0 - self.pulso) * falta)
        if self.suf is not None and (self.suf.examen or (self.suf.serena and self.sabe)):
            temperatura = 0.0               # se examina, o ya demostró que sin azar le va mejor
        if self.cuida:
            d = math.sqrt(max(self.v_cuad - self.v_media * self.v_media, 0.0))
            if self.valor < self.v_media and self.error <= self.error_lento:
                temperatura = temperatura * max(0.0, 1.0 - (self.v_media - self.valor) / max(d, 1e-9))
            self.v_media += (self.valor - self.v_media) / self.tau
            self.v_cuad += (self.valor * self.valor - self.v_cuad) / self.tau
        logit = self.W_a.w @ self.phi
        if self._con_turnos():
            self.ram.turnos.actua(self.W_a.w, self.phi, logit)
        logit = logit + sesgo
        if self.ejes is not None and self.ejes.averigua:
            self.ejes.averiguar(logit)
        if self.w_exp > 0:
            logit = logit + self._sesgo_explorar()
        pide = self.ram.actos.pide() if self.ram is not None and self.ram.actos is not None else None
        if pide is not None:
            logit[pide] += EMPUJON
        z = logit / max(temperatura, 1e-3)
        z = z - z.max()
        pi = np.exp(z)
        pi /= pi.sum()
        u = self.rng.random()
        if self.parejo:
            self.fase_u = u if self.fase_u is None else (self.fase_u + AUREA) % 1.0
            u = self.fase_u
        a = int(np.searchsorted(np.cumsum(pi), u * (1 - 1e-12)))
        if self.reparte_sabe and not self.sabe:
            self.debe[:] = 0.0          # aprendiendo no se debe nada
        if (self.reparte or (self.reparte_sabe and self.sabe)) and temperatura > 1e-3:
            self.debe += pi
            a = int(np.argmax(self.debe))
            self.debe[a] -= 1.0
        if self.busca is not None:
            n = self.busca.pruebas
            a = self.busca.elige(self._ve, a, self._le_sobra)
            if self.busca.pruebas > n:
                self.ram.anota("busca")
        self._desobedecio = self._desobedecio or bool(logit[a] < logit.max())          # hizo algo distinto de lo que prefería
        self.pi = pi
        self._limpio = self._limpio and bool(pi[a] >= pi.max())
        if self.pulso_por == "margen":
            u = 1.0 / self.n_acciones
            self.confianza += ((float(pi.max()) - u) / (1.0 - u) - self.confianza) / self.tau
        gl = self.gamma * g.lam
        oh = np.zeros(self.n_acciones)
        oh[a] = 1.0
        self.w_c.eleg *= gl
        self.w_c.eleg[0] += self.phi
        self.W_a.eleg *= gl
        self.W_a.eleg += np.outer(oh - pi, self.phi)
        # lo que no tiene elegibilidad no aprende: sus pesos nacen en 0 y ahí quedan
        if "rasgos_actor" in self.sin:
            self.W_a.eleg[:, self.n_entrada:self.n_rasgos] = 0.0
        if "rasgos_critico" in self.sin:
            self.w_c.eleg[:, self.n_entrada:self.n_rasgos] = 0.0
        self._a_prev = a
        if self.rastro > 0:
            self._temp = max(temperatura, 1e-3)
            self.camino.append([self.phi.copy(), a, 0.0, 1.0 if self.rastro_siempre else self._n_exp])
            while len(self.camino) > 1.0 / (1.0 - self.gamma):
                self.camino.popleft()
        if self.capas_tf and self._e is not None:
            for l, x in self._psi_tf(self._e, oh, pi).items():
                self.E_tf[l] *= gl
                self.E_tf[l] += x
        return a

    # ------------------------------------------------------------------ repaso despierto (H1)
    def quiere_repasar(self) -> int:
        """Cuántas transiciones recientes pide repasar en este paso (0 si ninguna): cuando la
        sorpresa de este paso, max(|delta| / su media lenta, error de anticipación / su media lenta),
        supera kappa y no está en el período refractario. No repasa dormida ni congelada."""
        rd = self.rd
        if rd is None or self.pendientes > 0 or self.plasticidad == "congelada" or self._refractario > 0:
            return 0
        if max(self._z_delta, self._z_err) < rd["kappa"]:
            return 0
        self._refractario = rd["largo"]
        return rd["largo"]

    def _reactivar(self, x: np.ndarray):
        """Reactivación de una entrada guardada, sin tocar el estado de la percepción: (código
        sensorial, activaciones, rasgos del actor y del crítico). Sus spikes se cobran."""
        xr = np.clip(np.asarray(x, np.float32)[self.sentidos], 0.0, 1.0)
        if self.capa_rala is not None:
            xr = self.capa_rala(xr)
        e = self.red.forward(xr)
        s = self._spikes(e)
        self._spk += s
        self.cuenta["spk_aprender"] += s
        self.cuenta["spk_repaso"] += s
        h = np.concatenate([e[l] for l in range(1, self.red.L)]).astype(np.float64)
        xn = x / (np.linalg.norm(x) + 1e-9)
        return xr, e, np.concatenate([3.0 * xn, self.escala_rasgos * h])

    def repasar(self, transiciones) -> None:
        """Re-exposición a las transiciones dadas (lo más reciente primero) con las reglas locales de
        la red: el crítico y el actor con el error de TD de un paso, recalculado con los pesos de ahora
        (en orden inverso, el valor recién aprendido de un estado entra en el error del anterior); las
        ocultas con la anticipación del símbolo que llegó, con la compuerta de las ocultas, y con el
        tercer factor si está. Sin observar: ni el circuito lateral, ni la novedad, ni el hipocampo
        cambian. Las elegibilidades en línea no se tocan."""
        if not transiciones:
            return
        g = self.g
        c = self.cuenta
        syn0 = self._syn
        c["barridos"] += 1
        red = self.red
        _, _, phi_sig = self._reactivar(transiciones[0].x_sig)
        for tr in transiciones:
            xr, e, phi = self._reactivar(tr.x)
            delta = float(np.clip(tr.r + g.gamma * float(self.w_c.w[0] @ phi_sig) - float(self.w_c.w[0] @ phi),
                                  -5.0, 5.0))
            k = tr.gan * delta / (1.0 + float(phi @ phi))
            z = (self.W_a.w @ phi + tr.sesgo) / max(tr.T, 1e-3)
            z = z - z.max()
            pi = np.exp(z)
            pi /= pi.sum()
            oh = np.zeros(self.n_acciones)
            oh[tr.a] = 1.0
            if delta != 0.0:
                self._aplicar(self.w_c, g.eta_critico * k * phi[None, :])
                self._aplicar(self.W_a, g.eta_actor * k * np.outer(oh - pi, phi))
            p = self.probabilidad_evento(self._nec, self._E)
            if self.capas and (p >= 1.0 or (p > 0.0 and self.azar_repaso.random() < p)):
                if tr.valido:
                    self._plasticidad_sin_observar(e, red.deltas(e, self._T[int(tr.simbolo)]))
                if self.capas_tf and delta != 0.0:
                    self._tercer_factor(k, self._psi_tf(e, oh, pi))
            c["repasadas"] += 1
            phi_sig = phi
        d = self._syn - syn0
        c["syn_repaso"] += d

    def _plasticidad_sin_observar(self, e, d) -> None:
        """La plasticidad de anticipación de las capas plásticas (la traza de la velocidad por modo o la
        proyectada), sin actualizar las estadísticas del circuito lateral. Las sinapsis se cobran."""
        red = self.red
        n_syn = 0
        for l in self.capas:
            if self.vm is not None and l in self.vm.circ:
                # la traza sin observar; sus spikes laterales se cobran (como en el sueño)
                s0 = self.vm.spk_sin_observar
                Xp = self.vm.traza(l, self.vm.aumentar(e[l - 1][None]), observar=False)
                s1 = int(round(self.vm.spk_sin_observar - s0))
                self._spk += s1
                self.cuenta["spk_aprender"] += s1
                self.cuenta["spk_lateral"] += s1
                self.cuenta["spk_repaso"] += s1
                u = (red.eta * np.outer(d[l], Xp[0])).astype(red.W[l].dtype)
                dW, db = u[:, :-1], u[:, -1]
            elif self.ph is not None and len(self.ph.circ[l].M):
                Xh, _ = self.ph.circ[l].proyectar(self.ph.aumentar(e[l - 1][None]))
                u = (red.eta * np.outer(d[l], Xh[0])).astype(red.W[l].dtype)
                dW, db = u[:, :-1], u[:, -1]
            else:
                dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
                db = (red.eta * d[l]).astype(red.b[l].dtype)
            m = np.abs(dW) >= self.resolucion
            n_syn += int(m.sum())
            red.W[l] += dW * m
            if "sesgos" not in self.sin:
                red.b[l] += db
            if self.prof is not None:
                n_syn += self._vuelta_aprende(l, dW * m)
        self._syn += n_syn
        self.cuenta["syn_red"] += n_syn

    def actividad(self) -> tuple[int, int]:
        return self._spk, self._syn
