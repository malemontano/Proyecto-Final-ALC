# Calibración y pose de la cámara

## ¿De qué trata este proyecto?

Cuando sacás una foto, el mundo en 3D se aplasta en una imagen plana. En la imagen no se puede saber directamente qué tan lejos está algo ni cuánto mide. Una persona que sale chica en una foto puede estar lejos o ser bajita, y con los píxeles solos no se distingue.

Este proyecto resuelve ese problema: usa álgebra lineal para recuperar información del mundo real a partir de una foto. La idea es que, si conocés las medidas reales de unos pocos puntos de la escena, por ejemplo las líneas de una cancha de fútbol, podés calcular:

- **Dónde estaba la cámara y hacia dónde miraba.** Esto se llama la *pose* de la cámara.
- **Cómo la cámara convierte el mundo en una imagen.** Esto se llama la *calibración*, y tiene que ver con cosas como la distancia focal del lente.
- **Dónde está realmente cada cosa que aparece en la foto.** Por ejemplo, a cuántos metros del arco estaba un jugador.

Con eso se pueden hacer cosas como medir distancias reales sobre el pasto, decidir si un jugador estaba en posición adelantada, calcular a qué velocidad iba un auto a partir de dos fotos, o ayudar a un dron a aterrizar sobre una marca en el piso.

Es la misma idea detrás de los radares de velocidad, del VAR en el fútbol y de la visión de muchos robots.

## ¿Cómo funciona, en una frase?

Se compara dónde *deberían* verse unos puntos conocidos del mundo con dónde aparecen realmente en la foto, y con esa diferencia se calcula, resolviendo sistemas de ecuaciones con matrices, cómo está puesta y cómo funciona la cámara.

Este proyecto está desarrollado en el marco de la materia Álgebra Lineal Computacional (UBA Exactas, 2do cuatrimestre 2026). Todo el álgebra lineal (productos de matrices, inversa, LU, Cholesky, SVD, autovalores) está implementada en un módulo propio, alc.py, sin usar las rutinas de álgebra lineal de NumPy.

## Qué se implementa
 
**Modelo de cámara pinhole.** Un punto del mundo (X, Y, Z) se proyecta a un píxel (u, v) mediante M = K [R | t], donde K contiene los parámetros intrínsecos (distancias focales, punto principal, skew) y [R | t] la pose de la cámara.
 
**1. Calibración con puntos 3D (DLT).**
- Armado del sistema lineal Q m = 0 a partir de correspondencias punto 3D / píxel.
- Resolución por mínimos cuadrados con restricción ||m|| = 1, usando la SVD de Q.
- Descomposición de M en K, R y t, imponiendo que R sea ortonormal.
- Opción para forzar skew nulo y/o αu = αv.
 
**2. Calibración con puntos coplanares (método de Zhang).**
- Estimación de la homografía H de un plano a la imagen (DLT en 2D), con normalización isotrópica de Hartley para mejorar el condicionamiento numérico.
- A partir de varias vistas de un plano, se arma un sistema para B = K^-T K^-1, se factoriza con Cholesky y se obtiene K.
- Recuperación de la pose de cada vista (R, t) desde H y K, con reortonormalización por SVD.
 
**3. Aplicaciones con homografías.**
- Ubicación de jugadores en una cancha de fútbol llevando puntos de la imagen al plano del piso con H^-1, y dibujo de círculos de 1 m sobre el césped proyectando con H.
- Trazado de la línea de fuera de juego en una foto.
 
**4. Velocidad real de agentes en una calle.**
- Calibración de una cámara de calle a partir de puntos de referencia del mundo, incluyendo puntos que no están todos en el mismo plano.
- Estimación de la pose y reproyección de 51 puntos sobre la imagen, con análisis del error de reproyección.
- Cálculo de velocidades a partir de las posiciones en el piso (vía H^-1) y los instantes de captura.
 
**5. POSIT (aterrizaje de un dron).**
- Estimación iterativa de la pose respecto de una mira en forma de H, para el caso coplanar.
- En cada iteración se resuelven las dos soluciones posibles y se elige la de menor error cuadrático medio, descartando las que dejan puntos detrás de la cámara.
 
## Estructura
 
```
├── alc.py             # módulo de álgebra lineal y de calibración/pose
├── TP.ipynb           # notebook con los ejercicios, resultados y análisis
├── datos_ej3.py       # puntos marcados a mano en las imágenes del tablero (ej. 3)
├── datos_ej4.py       # puntos marcados a mano en las fotos de la cancha (ej. 4)
├── datos_ej5.py       # puntos marcados a mano en las capturas de la calle (ej. 5)
├── calib/             # datos de calibración (3D y tableros coplanares)
├── gs_dataset/        # capturas de video de la esquina Salguero y Güemes
├── salguero/          # puntos de referencia y capturas de la calle
├── futbol/            # fotos de la cancha
└── README.md
```

## Requisitos
 
- Python 3.10 o superior
- NumPy, Matplotlib y OpenCV (este último solo para leer y mostrar imágenes; los cálculos no lo usan)
 
```
pip install numpy matplotlib opencv-python
```
 
## Uso
 
Abrir el notebook y ejecutar las celdas en orden. Las funciones principales viven en `alc.py`:
 
| Función | Qué hace |
|---|---|
| `obtenerQ3d`, `resolverDLT3D` | Arman y resuelven el DLT en 3D |
| `devolverMatricesCalibracion3d` | Descompone M en K, R y t |
| `obtenerQ2d`, `calcularHomografia2D` | Homografía plano-imagen |
| `armarA`, `calcularMatrizK2D` | Método de Zhang |
| `obtenerPose2D` | Pose (R, t) a partir de H y K |
| `normalizarHartley` | Normalización isotrópica de puntos |
| `errorReproyeccion` | Error de reproyección en píxeles |
| `aplicarPOSIT` | Pose iterativa para el caso coplanar |

## Datos

Por derechos del material, las imágenes y archivos de datos del curso no están incluidos en este repositorio (`gs_dataset/`, `calib/`, `futbol/`, `salguero/`, `K.csv`). Para reproducir los resultados, descargalos del material de la materia y colocalos con esta estructura de carpetas.

Lo que sí está incluido son los puntos marcados a mano sobre esas imágenes (`datos_ej3.py`, `datos_ej4.py`, `datos_ej5.py`), con comentarios que indican a qué imagen y a qué punto corresponde cada fila.

## Referencias
 
- Z. Zhang, *A flexible new technique for camera calibration*, IEEE TPAMI 22(11), 2000.
- R. Hartley, *In defense of the eight-point algorithm*, IEEE TPAMI 19(6), 1997.
- D. Oberkampf, D. DeMenthon y L. Davis, *Iterative pose estimation using coplanar feature points*, CVIU 63(3), 1996.
- C. Ricolfe Viala y A. J. Sánchez Salmerón, *Procedimiento completo para el calibrado de cámaras utilizando una plantilla plana*, RIAI 5(1), 2008.
