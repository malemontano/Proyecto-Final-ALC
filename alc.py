import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as imgplt

## FUNCIONES MÓDULO ALC


def norma(x, p):
    """
    Calcula la norma-p de un vector x (o la norma infinito si p == "inf" buscando el máximo valor absoluto)
    Recibe el vector x y el orden p
    Devuelve un escalar
    """
    if p == "inf":
        maximo = abs(x[0])
        for elem in x:
            if abs(elem) > maximo:
                maximo = abs(elem)
        return maximo
    sum = 0
    for elem in x:
        sum += abs(elem) ** p
    return sum ** (1 / p)


def calcularAx(A, x):
    """
    Calcula el producto matriz-vector Ax recorriendo filas y columnas con sumatorias.
    Recibe una matriz A y un vector x
    Devuelve el vector resultado
    """
    filas = A.shape[0]
    columnas = A.shape[1]

    result = np.zeros(filas)

    for i in range(filas):
        resultado = 0

        for j in range(columnas):
            resultado += A[i][j] * x[j]

        result[i] = resultado

    return result


def productoInterno(v, w):
    """
    Calcula el producto escalar entre dos vectores sumando el producto componente a componente.
    Recibe vectores v y w.
    Devuelve el resultado escalar.
    """
    resultado = 0

    for i in range(len(v)):
        resultado += v[i] * w[i]

    return resultado


def traspuesta(A):
    """
    Construye la matriz traspuesta intercambiando filas por columnas.
    Recibe una matriz A.
    Devuelve la matriz traspuesta T.
    """
    filas = A.shape[0]
    columnas = A.shape[1]

    T = np.zeros((columnas, filas))

    for i in range(filas):
        for j in range(columnas):
            T[j][i] = A[i][j]

    return T


def multiplicarMatrices(A, B):
    """
    Multiplica dos matrices A y B acumulando productos entre columnas de A y filas de B.
    Recibe las matrices A y B.
    Devuelve la matriz producto C.
    """
    filas = A.shape[0]
    columnas = B.shape[1]
    comunes = A.shape[1]
    C = np.zeros((filas, columnas))
    for k in range(comunes):
        C += A[:, k : k + 1] * B[k : k + 1, :]

    return C


def calculaLU(A):
    """
    Realiza la factorización LU sin pivoteo mediante eliminación gaussiana.
    Recibe una matriz cuadrada A.
    Devuelve L, U y la cantidad de operaciones (o None, None, 0 si algún pivote es cero).
    """
    if A is None:
        return None, None, 0
    n, m = np.shape(A)
    if n != m:
        return None, None, 0
    L = np.eye(m)
    U = np.copy(A)
    operaciones = 0

    # recorremos pivotes de la diagonal
    for k in range(n - 1):
        if U[k][k] == 0:  # si pivote es 0 no se puede calcular multiplicador
            return None, None, 0
        for i in range(k + 1, n):  # recorremos filas debajo del pivote
            escalar = U[i][k] / U[k][k]  # multiplicador para hacer 0
            L[i][k] = escalar
            operaciones += 1

            for j in range(k + 1, n):  # modifico desde la columna del pivote
                U[i][j] = U[i][j] - escalar * U[k][j]
                operaciones += 2

            U[i][k] = 0

    if U[n - 1][n - 1] == 0:  # chequeamos que el ultimo pivote no sea 0
        return None, None, 0

    return L, U, operaciones


def inf(L, b, x, n):
    """
    Resuelve el sistema triangular inferior.
    Recibe la matriz L, el vector b, el vector x inicializado y la dimensión n.
    Devuelve el vector solución x.
    """
    for i in range(0, n):
        x[i] = b[i]
        for j in range(i):
            x[i] -= L[i][j] * x[j]
        x[i] = x[i]
    return x


def sup(L, b, x, n):
    """
    Resuelve el sistema triangular superior Ux = b.
    Recibe la matriz triangular superior L, el vector b, el vector x inicializado y la dimensión n.
    Devuelve el vector solución x.
    """
    for i in range(n - 1, -1, -1):
        x[i] = b[i]
        for j in range(n - 1, i, -1):
            x[i] -= L[i][j] * x[j]
        x[i] = x[i] / L[i][i]
    return x


def res_tri(L, b, inferior=True):
    """
    Resuelve un sistema lineal triangular llamando a inf o sup según el parámetro inferior.
    Recibe una matriz triangular L, el vector b y el booleano inferior.
    Devuelve el vector solución x o None si hay ceros en la diagonal.
    """
    n, m = np.shape(L)
    x = np.zeros(n)
    for i in range(n):
        if L[i][i] == 0:
            return None
    if inferior:
        return inf(L, b, x, n)
    return sup(L, b, x, n)


def diagonal(A):
    """
    Extrae la diagonal principal de una matriz dejando ceros en el resto de las posiciones.
    Recibe una matriz A.
    Devuelve la matriz diagonal D.
    """
    n, m = np.shape(A)
    D = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            if j == i:
                D[i][j] = A[i][j]
    return D


def inversa(A):
    """
    Calcula la inversa de A factorizándola con LU y resolviendo Ax_i = e_i para cada vector canónico.
    Recibe una matriz cuadrada A.
    Devuelve la matriz inversa o None si no es invertible.
    """
    n, _ = np.shape(A)
    L, U, _ = calculaLU(A)
    if L is None or U is None:
        return None
    I = np.eye(n)
    inv = np.zeros((n, n))
    for i in range(n):
        e_i = I[:, i]
        y = res_tri(L, e_i)
        x = res_tri(U, y, False)

        inv[:, i] = x
    return inv


def calculaLDV(A):
    """
    Descompone A en LDV a partir de su descomposición LU, extrayendo la diagonal D de U y normalizando U para obtener V.
    Recibe una matriz cuadrada A.
    Devuelve L, D y V (o None si falla LU).
    """
    L, U, _ = calculaLU(A)
    if L is None or U is None:
        return None

    D = diagonal(U)
    V = np.copy(U)
    n, _ = np.shape(V)

    for i in range(n):
        for j in range(n):
            V[i][j] /= D[i][i]

    return L, D, V


def esCuadrada(A):
    """
    Verifica si una matriz tiene igual cantidad de filas y columnas.
    Recibe una matriz A.
    Devuelve un booleano.
    """
    n, m = np.shape(A)
    return n == m


def esSimetrica(A, atol):
    """
    Verifica si una matriz es cuadrada y simétrica dentro de una tolerancia atol.
    Recibe una matriz A y la tolerancia atol.
    Devuelve un booleano.
    """
    if not (esCuadrada(A)):
        return False
    n, m = np.shape(A)
    T = traspuesta(A)

    for i in range(n):
        for j in range(m):
            if abs(A[i][j] - T[i][j]) > atol:
                return False
    return True


def productoVectorial(i, j):
    """
    Calcula el producto cruz entre dos vectores en R3.
    Recibe dos vectores i y j.
    Devuelve el vector perpendicular resultado.
    """
    return np.array(
        [
            i[1] * j[2] - i[2] * j[1],
            i[2] * j[0] - i[0] * j[2],
            i[0] * j[1] - i[1] * j[0],
        ]
    )


def esSDP(A, atol=1e-10):
    """
    Verifica si una matriz es simétrica definida positiva chequeando simetría y que los pivotes de D sean mayores a atol.
    Recibe una matriz A y una tolerancia atol.
    Devuelve un booleano.
    """
    if not (esSimetrica(A, atol)):
        return False

    LDV = calculaLDV(A)

    if LDV is None:
        return False

    L, D, V = LDV

    n, _ = np.shape(D)

    for i in range(n):
        if D[i][i] <= atol:
            return False

    return True


def calculaCholesky(A, atol=1e-10):
    """
    Calcula L de Cholesky (A = LL^T) a partir de LDV haciendo L * D^(1/2) si A es simetrica definida positiva.
    Recibe una matriz A y una tolerancia atol.
    Devuelve la matriz L o None si no es simetrica definida positiva.
    """
    if not (esSDP(A, atol)):
        return None

    if calculaLDV(A) is None:
        return None

    L, D, V = calculaLDV(A)

    n, _ = np.shape(D)

    for i in range(n):
        D[i][i] = np.sqrt(D[i][i])

    return multiplicarMatrices(L, D)


def metpot2k(A, tol=1e-15, K=1000):
    """
    Estima el autovalor mayor y su autovector asociado usando el método de la potencia desde un vector aleatorio.
    Recibe una matriz A, la tolerancia tol y el máximo de iteraciones K.
    Devuelve el autovector v, el autovalor dominante y la cantidad de iteraciones realizadas.
    """
    n, _ = np.shape(A)

    v = np.random.rand(n)
    v = v / norma(v, 2)

    for k in range(int(K)):
        v_anterior = v.copy()
        Av_anterior = calcularAx(A, v_anterior)
        norma_Av = norma(Av_anterior, 2)
        v = Av_anterior / norma_Av
        Av = calcularAx(A, v)

        autovalor = productoInterno(v, Av)

        error = min(norma(v - v_anterior, 2), norma(v + v_anterior, 2))
        residuo = norma(Av - autovalor * v, 2)
        if error < tol and residuo < tol:
            return v, autovalor, k
    return v, autovalor, int(K)


def diagRH(A, tol=1e-15, K=10000):
    """
    Diagonaliza una matriz simétrica recursivamente usando metpot2k.
    Recibe una matriz simétrica A, una tolerancia tol y el máximo de iteraciones K.
    Devuelve la matriz ortogonal de autovectores S y la matriz diagonal de autovalores D.
    """
    if not esSimetrica(A, tol):
        return None

    n, _ = np.shape(A)
    v, autovalor, _ = metpot2k(A, tol, K)

    e = np.zeros(n)
    e[0] = 1

    w = e - v
    norma_w = norma(w, 2)

    if norma_w < tol:
        H_v = np.eye(n)
    else:
        w_col = w.reshape(n, 1)
        w_fil = w.reshape(1, n)
        H_v = np.eye(n) - 2 * (multiplicarMatrices(w_col, w_fil) / norma_w**2)

    if n == 2:
        return H_v, multiplicarMatrices(H_v, multiplicarMatrices(A, H_v.T))

    B = multiplicarMatrices(H_v, multiplicarMatrices(A, H_v.T))

    B = (B + traspuesta(B)) / 2

    Az = B[1:, 1:]
    res_recur = diagRH(Az, tol, K)
    Sz, Dz = res_recur

    D = np.zeros((n, n))
    D[0][0] = autovalor
    D[1:, 1:] = Dz

    P = np.zeros((n, n))
    P[0][0] = 1
    P[1:, 1:] = Sz

    S = multiplicarMatrices(H_v, P)

    return (
        S,
        D,
    )  # devuelve S matriz ortogonal con autovectores como columnas y D matriz diagonal con autovalores en la diagonal


def calcularSVD(A, k="max", K=1000, tol=1e-15):
    """
    Calcula la descomposición en valores singulares diagonalizando A^T * A para asi obtener V y sigma, y luego U = AV / sigma.
    Recibe una matriz A, la cantidad de valores singulares k, el máximo de iteraciones K y la tolerancia tol.
    Devuelve U, sigma y V.
    """
    m, n = np.shape(A)
    At = traspuesta(A)

    Asim = multiplicarMatrices(At, A)

    S, D = diagRH(Asim, tol, K)

    autovalores = []
    autovectores = []

    for i in range(len(D)):
        if D[i][i] > tol:
            autovalores.append(D[i][i])
            autovectores.append(S[:, i] / norma(S[:, i], 2))

    if k == "max":
        singulares = len(autovalores)
    else:
        singulares = min(k, len(autovalores))

    sigma = np.zeros(singulares)
    V = np.zeros((n, singulares))
    U = np.zeros((m, singulares))

    for i in range(singulares):
        sigma[i] = autovalores[i] ** (1 / 2)
        V[:, i] = autovectores[i]

    B = multiplicarMatrices(A, V)

    for i in range(singulares):
        U[:, i] = B[:, i] / sigma[i]

    return U, sigma, V


def svd_reducida(A, k="max", tol=1e-15, K=1000):
    """
    Calcula la SVD reducida aplicando calcularSVD sobre A si m >= n, o sobre A^T invirtiendo U y V si m < n.
    Recibe una matriz A, la cantidad de valores singulares k, la tolerancia tol y el máximo de iteraciones K.
    Devuelve U, sigma y V.
    """
    m, n = A.shape

    if m >= n:
        return calcularSVD(A, k, K, tol)

    else:
        V, sigma, U = calcularSVD(traspuesta(A), k, K, tol)
        return U, sigma, V


def QR_con_GS(A, tol=1e-12, retorna_nops=False):
    """
    Descopone una matriz cuadrada A en QR aplicando el proceso de ortonormalización de Gram-Schmidt.
    Recibe una matriz cuadrada A, la tolerancia tol y el booleano retorna_nops.
    Devuelve las matrices Q y R (o None si no es cuadrada).
    """
    n, m = np.shape(A)

    if n != m:
        return None

    Q = np.zeros((n, n))
    R = np.zeros((n, n))

    for i in range(n):
        v_i = A[:, i].copy()

        for j in range(i):
            q_j = Q[:, j]

            mult = 0
            for k in range(n):
                mult += q_j[k] * A[k, i]

            if abs(mult) < tol:
                R[j, i] = 0
            else:
                R[j, i] = mult

            v_i -= R[j, i] * q_j

        norma_i = norma(v_i, 2)

        if abs(norma_i) < tol:
            R[i, i] = 0
        else:
            R[i, i] = norma_i
            Q[:, i] = v_i / R[i, i]

    return Q, R


def errorReproyeccion(K, R, t, objPts, imgPts, H=None):
    """
    Calcula el error de reproyección utilizando K, R, t
    o una homografía H.

    Recibe:
        K: matriz intrínseca (3x3).
        R: matriz de rotación (3x3).
        t: vector de traslación (3,).
        objPts: puntos del mundo (n,3) o del plano (n,2).
        imgPts: puntos observados (n,2).
        H: homografía opcional (3x3).

    Devuelve:
        Error medio y error máximo en píxeles.
    """

    errores = []

    for i in range(len(objPts)):
        if H is not None:
            # Proyección mediante homografía
            P = np.array([objPts[i, 0], objPts[i, 1], 1])
            p_hom = calcularAx(H, P)

        else:
            # Proyección mediante K, R y t
            if len(objPts[i]) == 2:
                P = np.array([objPts[i, 0], objPts[i, 1], 0])
            else:
                P = objPts[i]

            P_cam = calcularAx(R, P) + t
            p_hom = calcularAx(K, P_cam)

        u = p_hom[0] / p_hom[2]
        v = p_hom[1] / p_hom[2]

        punto_reproyectado = np.array([u, v])

        error = norma(imgPts[i] - punto_reproyectado, 2)
        errores.append(error)

    return np.mean(errores), np.max(errores)


##Ejercicio 2.A ##
"""Método Tsai: Calibración de la cámara DLT en 3 dimensiones"""


def obtenerQ3d(imgPts, objPts):
    """
    Construye la matriz Q para calcular la matriz de proyección M.

    Recibe:
        imgPts: coordenadas 2D de los puntos en la imagen.
        objPts: coordenadas 3D de los puntos del tablero.

    Devuelve:
        Q: matriz de correspondencias.
    """
    n = imgPts.shape[0]
    Q = np.zeros((2 * n, 12))

    for i in range(n):
        U, V, W = objPts[i]
        u, v = imgPts[i]
        Q[2 * i, :] = [U, V, W, 1, 0, 0, 0, 0, -u * U, -u * V, -u * W, -u]
        Q[2 * i + 1, :] = [0, 0, 0, 0, U, V, W, 1, -v * U, -v * V, -v * W, -v]
    return Q


##Ejercicio 2.B ##
def resolverDLT3D(Q):
    """
    Obtiene la matriz de proyección M.

    Recibe:
        Q: matriz de correspondencias.

    Devuelve:
        M: matriz de proyección de tamaño 3x4.
    """
    _, _, V = svd_reducida(Q)
    autovect_1 = V[:, -1]
    m = autovect_1 / norma(autovect_1, 2)
    return m.reshape(3, 4)


## Ejercicio 2.C / 2.D ##


def determinante3x3(A):
    """
    Calculo de determinante de matriz 3x3
    Recibe matriz 3x3 A.
    Devuelve el determinante de esta.
    """
    return (
        A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
        - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
        + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
    )


def devolverMatricesCalibracion3d(M, igualar_alpha=False, gamma_cero=False):
    """
    Descompone la matriz de proyección M para obtener los parámetros de la cámara.

    Recibe:
        M: matriz de proyección.
        igualar_alpha: permite imponer alpha_u = alpha_v.
        gamma_cero: permite imponer un sesgo nulo.

    Devuelve:
        R: matriz de rotación.
        t: vector de traslación.
        K: matriz de parámetros intrínsecos.
    """

    # M = K[R|t] = [KR|Kt] --> b = Kt
    A = M[:, :3]
    # A = sKR con s un factor de escala

    # Corregimos el signo global para que det(A) sea positivo.
    det_A = determinante3x3(A)

    if det_A < 0:
        M = -M
        A = -A

    # A = KR => A^(-1) = R^T K^(-1)
    A_inv = inversa(A)
    Q_qr, R_qr = QR_con_GS(A_inv)
    # usamos descomp QR para encontrar R^t ortogonal y K^-1 triang sup

    # Recuperamos K y R.
    K = inversa(R_qr)
    # Da una K multiplicada por un factor de escala s
    R = traspuesta(Q_qr)

    # Corregimos los signos de la diagonal de K.
    for i in range(3):
        if K[i, i] < 0:
            K[:, i] = -K[:, i]
            R[i, :] = -R[i, :]
    # K[R|t] == [KR|Kt], Kt===sKt, K⁻¹b = (sK)⁻¹(sKt) = t, se cancela el factor de escala
    # Calculamos t ANTES de normalizar K.
    # Como M[:, 3] = Kt, tenemos t = K^(-1)b.
    b = M[:, 3:4]  # sKt
    t = multiplicarMatrices(inversa(K), b)
    t = t[:, 0]

    # Normalizamos K para que K[2,2] = 1.
    K = K / K[2, 2]

    if igualar_alpha:
        promedio = (K[0, 0] + K[1, 1]) / 2
        K[0, 0] = promedio
        K[1, 1] = promedio

    if gamma_cero:
        K[0, 1] = 0

    return R, t, K


def recalcularPose3d(M, K_mod):
    """
    Recalcula los parámetros extrínsecos a partir de una K modificada.

    Recibe:
        M: matriz de proyección original.
        K_mod: matriz intrínseca.

    Devuelve:
        R_nueva: matriz de rotación reajustada.
        t_nueva: vector de traslación reajustado.
    """
    if determinante3x3(M[:, :3]) < 0:
        M = -M

    K_inv = inversa(K_mod)
    Rt_aprox = multiplicarMatrices(K_inv, M)

    A_nueva = Rt_aprox[:, :3]
    b_nueva = Rt_aprox[:, 3:4]

    # Restauramos la ortogonalidad mediante QR
    R_nueva, _ = QR_con_GS(A_nueva)

    # Garantizamos que el determinante sea positivo
    if determinante3x3(R_nueva) < 0:
        R_nueva[:, 2] = -R_nueva[:, 2]

    # Recuperamos el factor de escala
    escala = 0
    for i in range(3):
        escala += norma(A_nueva[:, i], 2)

    escala = escala / 3

    # Ajustamos la traslación
    t_nueva = (b_nueva / escala)[:, 0]

    return R_nueva, t_nueva


def comprobación_matriz_rotación(R):
    """
    Verifica que una matriz R sea una matriz de rotación válida.

    Recibe:
        R: matriz de rotación a verificar.

    Devuelve:
        Booleano que indica si R es ortogonal y su determinante es aproximadamente 1,
        utilizando una tolerancia de 1e-10.
    """
    RRt = multiplicarMatrices(R, traspuesta(R))
    det = determinante3x3(R)

    return abs(det - 1) <= 1e-10 and np.all(np.abs(RRt - np.eye(3)) <= 1e-10)


## Ejercicio 3.B ##
"""Método Zhang: Calibración desde puntos coplanares(Wi=0)"""


def obtenerQ2d(imgPts, objPts):
    """
    Construye la matriz Q para calcular la homografía.

    Recibe:
        imgPts: coordenadas de los puntos en la imagen.
        objPts: coordenadas de los puntos del tablero.

    Devuelve:
        Q: matriz del sistema homogéneo Qh = 0.
    """
    n = imgPts.shape[0]
    Q = np.zeros((2 * n, 9))

    for i in range(n):
        U, V = objPts[i]
        u, v = imgPts[i]
        Q[2 * i, :] = [U, V, 1, 0, 0, 0, -u * U, -u * V, -u]
        Q[2 * i + 1, :] = [0, 0, 0, U, V, 1, -v * U, -v * V, -v]
    return Q


## Ejercicio 3.C ##
def armarVectorVij(ci, cj):
    """dadas dos columnas de H ci cj, define un vect vij que permite escribir ci^t*B*cj=vij^t*b"""
    return np.array(
        [
            ci[0] * cj[0],
            ci[0] * cj[1] + ci[1] * cj[0],
            ci[1] * cj[1],
            ci[0] * cj[2] + ci[2] * cj[0],
            ci[1] * cj[2] + ci[2] * cj[1],
            ci[2] * cj[2],
        ]
    )


def armarA(Hlst):
    """
    Construye la matriz A.

    Recibe:
        Hlst: lista de homografías de las imágenes.

    Devuelve:
        A: matriz de restricciones (2n, 6).
    """
    A = np.zeros((2 * len(Hlst), 6))
    for i in range(len(Hlst)):
        H = Hlst[i]
        c1 = H[:, 0]
        c2 = H[:, 1]

        v12 = armarVectorVij(c1, c2)
        v11 = armarVectorVij(c1, c1)
        v22 = armarVectorVij(c2, c2)
        ## Cada vista me da 2 ecs: v12^tb=0 y (v11-v22)^tb=0, me definen 2 filas de A(Luego queremos resolver Ab=0)
        A[2 * i, :] = v12
        A[2 * i + 1, :] = v11 - v22

    return A


## Ejercicio 3.D ##


def calcularMatrizK2D(A):
    """
    Calcula la matriz intrínseca K mediante el método de Zhang.

    Recibe:
        A: matriz de restricciones.

    Devuelve:
        K: matriz de parámetros intrínsecos o None si no se puede realizar Cholesky.
    """
    U, sigma, V = svd_reducida(A)

    b = V[:, -1]  # vector asociado a menor valor singular

    B = np.zeros((3, 3))

    ## Armamos la matriz B usando el vector b y sabiendo que B es simetrica
    B[0][0] = b[0]
    B[0][1] = B[1][0] = b[1]
    B[0][2] = B[2][0] = b[3]
    B[1][1] = b[2]
    B[1][2] = B[2][1] = b[4]
    B[2][2] = b[5]

    ## Corregimos signo, para que sea sdp y no haya problemas con cholesky
    if B[0][0] < 0:
        B = (-1) * B

    L = calculaCholesky(B)

    if L is None:
        return None
    ## LL^t = B.
    ## B=K^-tK^-1, K^-1 es triang superior,  L = K^-t, trasponemos e invertimos y obtenemos K: K = (L^t)^-1
    K = inversa(traspuesta(L))

    K = K / K[2][2]

    return K


# Ejercicio 3.E#


def obtenerPose2D(Hj, K):
    """
    Obtiene la pose de la cámara a partir de una homografía.

    Recibe:
        Hj: matriz de homografía.
        K: matriz de parámetros intrínsecos.

    Devuelve:
        Rj: matriz de rotación.
        tj: vector de traslación.
    """
    K_inv = inversa(K)

    # Hj = escala*K*[r1 | r2 | t]

    v1 = calcularAx(K_inv, Hj[:, 0])
    v2 = calcularAx(K_inv, Hj[:, 1])
    v3 = calcularAx(K_inv, Hj[:, 2])

    escala = 1.0 / norma(v1, 2)

    if v3[2] < 0:
        escala = -escala

    r1 = escala * v1
    r2 = escala * v2
    tj = escala * v3
    r3 = np.zeros(3)
    r3 = productoVectorial(r1, r2)

    R_aprox = np.zeros((3, 3))
    R_aprox[:, 0] = r1
    R_aprox[:, 1] = r2
    R_aprox[:, 2] = r3

    Rj, _ = QR_con_GS(R_aprox)

    # Garantizamos que sea una rotación con determinante positivo
    if determinante3x3(Rj) < 0:
        Rj[:, 2] = -Rj[:, 2]

    return Rj, tj


def reproyectarPuntosZhang(K, R, t, objPts):
    """
    Reproyecta los puntos del tablero utilizando K y la pose.

    Recibe:
        K: matriz de parámetros intrínsecos.
        R: matriz de rotación.
        t: vector de traslación.
        objPts: coordenadas de los puntos del tablero.

    Devuelve:
        Matriz (n, 2) con los puntos reproyectados en píxeles.
    """
    puntos_reproyectados = []

    for i in range(len(objPts)):
        P = np.array([objPts[i, 0], objPts[i, 1], 0])

        P_cam = calcularAx(R, P) + t
        p_hom = calcularAx(K, P_cam)

        u = p_hom[0] / p_hom[2]
        v = p_hom[1] / p_hom[2]

        puntos_reproyectados.append([u, v])

    return np.array(puntos_reproyectados)


def graficarReproyeccion(imagen_path, K, R, t, objPts, imgPts, titulo):
    """
    Muestra la imagen con los puntos observados y reproyectados.

    Recibe:
        imagen_path: ruta de la imagen.
        K: matriz de parámetros intrínsecos.
        R: matriz de rotación.
        t: vector de traslación.
        objPts: coordenadas de los puntos del tablero.
        imgPts: coordenadas de los puntos observados.
        titulo: título del gráfico.

    Devuelve:
        Muestra el gráfico con los errores de reproyección.
    """
    reproy = reproyectarPuntosZhang(K, R, t, objPts)
    error_medio, error_maximo = errorReproyeccion(K, R, t, objPts, imgPts)

    imagen = plt.imread(imagen_path)

    plt.figure(figsize=(8, 6))
    plt.imshow(imagen)

    # Puntos originales
    plt.scatter(imgPts[:, 0], imgPts[:, 1], color="blue", s=70, label="Puntos tomados")

    # Puntos reproyectados
    plt.scatter(
        reproy[:, 0],
        reproy[:, 1],
        color="violet",
        s=70,
        marker="x",
        label="Puntos reproyectados",
    )

    plt.title(
        f"{titulo}\nError medio = {error_medio:.4f} px, máximo = {error_maximo:.4f} px"
    )
    plt.legend()
    plt.show()


def errorReproyeccionGlobal(Hlst, K, objPts, imgPts):
    """
    Calcula el error de reproyección global de todas las imágenes.

    Recibe:
        Hlst: lista de homografías de cada imagen.
        K: matriz de parámetros intrínsecos (3x3).
        objPts: puntos del tablero (n,2).
        imgPts: lista de puntos observados de cada imagen.

    Devuelve:
        Error medio global y error máximo global en píxeles.
    """

    errores_medios = []
    errores_maximos = []

    for i in range(len(Hlst)):
        # Obtenemos la pose de cada imagen
        R, t = obtenerPose2D(Hlst[i], K)

        # Calculamos los errores de reproyección
        medio, maximo = errorReproyeccion(K, R, t, objPts, imgPts[i])

        errores_medios.append(medio)
        errores_maximos.append(maximo)

    # Error medio global
    error_medio_global = sum(errores_medios) / len(errores_medios)

    # Error máximo global
    error_maximo_global = max(errores_maximos)

    return error_medio_global, error_maximo_global


# Ejercicio 4#


def mostrar_imagen(ruta):
    """
    Lee una imagen y la muestra en pantalla usando Matplotlib.
    Recibe la ruta del archivo de imagen.
    No devuelve ningún valor.
    """
    imagen = imgplt.imread(ruta)

    plt.figure(figsize=(12, 8))

    plt.imshow(imagen)
    plt.show()


# A


def normalizarHartley(puntos):
    """
    Normalizacion isotropica de Hartley.
    Parametros: puntos (n,2).
    Devuelve: (puntosNorm, T). puntosNorm tiene centroide en el origen y distancia
    media al origen sqrt(2); T (3x3) cumple [pn; 1] = T [p; 1].
    """
    cx = np.mean(puntos[:, 0])
    cy = np.mean(puntos[:, 1])
    dist = np.sqrt((puntos[:, 0] - cx) ** 2 + (puntos[:, 1] - cy) ** 2)
    s = np.sqrt(2) / np.mean(dist)
    T = np.array([[s, 0.0, -s * cx], [0.0, s, -s * cy], [0.0, 0.0, 1.0]])
    puntosNorm = np.zeros(puntos.shape)
    puntosNorm[:, 0] = s * (puntos[:, 0] - cx)
    puntosNorm[:, 1] = s * (puntos[:, 1] - cy)
    return puntosNorm, T


def svd_completa(A, K=1000, tol=1e-15):
    """
    Calcula la SVD completa de A diagonalizando A^T * A para obtener V y sigma, y completando U a una base ortonormal de R^m.
    Recibe una matriz A, el máximo de iteraciones K y la tolerancia tol.
    Devuelve las matrices U, sigma y V.
    """
    m, n = np.shape(A)
    At = traspuesta(A)

    Asim = multiplicarMatrices(At, A)

    S, D = diagRH(Asim, tol, K)

    # Guardamos todos los autovectores
    V = np.zeros((n, n))

    for i in range(n):
        V[:, i] = S[:, i] / norma(S[:, i], 2)

    # Calculamos los valores singulares
    sigma = np.zeros((m, n))
    U = np.zeros((m, m))

    r = 0

    for i in range(min(m, n)):
        if D[i][i] > tol:
            sigma[i, i] = D[i][i] ** (1 / 2)
            U[:, i] = calcularAx(A, V[:, i]) / sigma[i, i]
            r += 1

    # Completamos las columnas que faltan de U
    for i in range(m):
        if r == m:
            break

        v = np.zeros(m)
        v[i] = 1

        # Ortogonalizamos respecto de las columnas anteriores
        for j in range(r):
            coef = 0

            for k in range(m):
                coef += v[k] * U[k, j]

            v = v - coef * U[:, j]

        if norma(v, 2) > 1e-10:
            U[:, r] = v / norma(v, 2)
            r += 1

    return U, sigma, V


def calcularHomografia2D(imgPts, objPts):
    """
    Estima la homografía H  usando la normalizacion Hartley, resolviendo Qh = 0 con svd_completa y desnormalizando el resultado.
    Recibe los puntos en imagen imgPts y los puntos en el plano objPts.
    Devuelve la matriz de homografía H normalizada por H[2,2].
    """
    imgNorm, Timg = normalizarHartley(imgPts)
    objNorm, Tmundo = normalizarHartley(objPts)

    Q = obtenerQ2d(imgNorm, objNorm)

    U, sigma, V = svd_completa(Q)

    h = V[:, -1]
    Hn = h.reshape(3, 3)

    H = multiplicarMatrices(multiplicarMatrices(inversa(Timg), Hn), Tmundo)

    return H / H[2, 2]


def calcularInvSVD(A, tol=1e-12):
    """
    Calcula la pseudoinversa (o inversa) de A mediante svd_reducida invirtiendo solo los valores singulares mayores a tol.
    Recibe una matriz A y la tolerancia tol.
    Devuelve la matriz pseudoinversa.
    """
    U, sigma, V = svd_reducida(A)

    sigma_inv = np.zeros((len(sigma), len(sigma)))

    for i in range(len(sigma)):
        if sigma[i] > tol:
            sigma_inv[i][i] = 1 / sigma[i]

    Ut = traspuesta(U)

    sigma_Ut = multiplicarMatrices(sigma_inv, Ut)

    return multiplicarMatrices(V, sigma_Ut)


def calcularDistanciaALineaGol(H, posicion_pies_enzo):
    """
    Mapea la posición en píxeles de los pies al plano de la cancha con H^-1 y calcula la distancia euclidiana al centro del arco.
    Recibe la homografía H y el vector posicion_pies_enzo.
    Devuelve un string con la distancia redondeada en metros.
    """
    H_inv = calcularInvSVD(H)
    transformacion = calcularAx(H_inv, posicion_pies_enzo)

    U_cancha = transformacion[0] / transformacion[2]
    V_cancha = transformacion[1] / transformacion[2]

    punto_arco_U = 105
    punto_arco_V = 34

    distancia = np.sqrt((punto_arco_U - U_cancha) ** 2 + (punto_arco_V - V_cancha) ** 2)

    return f"{round(distancia, 2)} metros"


# B


def crear_circulos(H, posiciones_jugadores):
    """
    Lleva las posiciones de los jugadores a la cancha con H^-1, genera circulos de 0.5m de radio y los proyecta a la imagen con H.
    Recibe la homografía H y las posiciones_jugadores en coordenadas homogéneas.
    Devuelve una lista con los puntos proyectados de cada elipse en la imagen.
    """
    H_inv = calcularInvSVD(H)

    coordenadas_plano = []

    # mapeo la posicion de cada jugador al plano de la cancha usando H-1
    for i in range(6):
        P = calcularAx(H_inv, posiciones_jugadores[i])

        coordenadas_plano.append([P[0] / P[2], P[1] / P[2]])

    # genero puntos del circulo
    puntos = []
    for i in range(6):
        puntos_jugador = []
        for k in range(100):
            angulo_k = (2 * np.pi * k) / 100

            U_k = coordenadas_plano[i][0] + 0.5 * np.cos(angulo_k)

            V_k = coordenadas_plano[i][1] + 0.5 * np.sin(angulo_k)

            puntos_jugador.append([U_k, V_k, 1])

        puntos.append(puntos_jugador)

    # proyectar los puntos del circulo en la cancha a la imagen usando H
    puntos_en_imagen = []

    for i in range(6):
        puntos_en_imagen_jugador = []
        for punto_jugador in puntos[i]:
            p = calcularAx(H, punto_jugador)

            puntos_en_imagen_jugador.append([p[0] / p[2], p[1] / p[2]])
        puntos_en_imagen.append(puntos_en_imagen_jugador)

    return puntos_en_imagen


def dibujar_circulos(H, posiciones_jugadores):
    """
    Genera los círculos proyectados con crear_circulos y los grafica en rojo sobre la imagen del gol de Enzo.
    Recibe la homografía H y las posiciones_jugadores.
    No devuelve ningún valor.
    """
    elipses = crear_circulos(H, posiciones_jugadores)
    imagen = imgplt.imread("futbol/test-gol-enzo.png")

    plt.figure(figsize=(8, 8))
    plt.imshow(imagen)

    for elipse in elipses:
        pts = np.array(elipse)
        plt.plot(pts[:, 0], pts[:, 1], color="red", linewidth=2)

    plt.show()


# C
def crear_recta_offside(H, posicion_defensor):
    """
    Lleva el pie del último defensor a la cancha con H^-1, arma una recta paralela a la línea de fondo y la proyecta a la imagen con H.
    Recibe la homografía H y el vector homogéneo posicion_defensor.
    Devuelve un array con las coordenadas en píxeles de la recta.
    """
    # mapear la posicion del pie del defensor al plano
    H_inv = calcularInvSVD(H)

    P = calcularAx(H_inv, posicion_defensor)

    U_cancha_defensor = P[0] / P[2]  # esto es lo que dejamos fijo para la recta

    puntos_recta = []

    for i in range(69):
        puntos_recta.append([U_cancha_defensor, i, 1])

    # paso los puntos de la recta a su equiv en imagen con H

    puntos_recta_imagen = []

    for i in range(2, 69):
        p = calcularAx(H, puntos_recta[i])
        puntos_recta_imagen.append([p[0] / p[2], p[1] / p[2]])

    return np.array(puntos_recta_imagen)


def dibujar_recta(H, posicion_defensor, posiciones_delanteros):
    """
    Grafica la recta de offside en rojo y las posiciones de los delanteros en azul sobre la imagen de posible fuera de juego.
    Recibe la homografía H, posicion_defensor y posiciones_delanteros.
    No devuelve ningún valor.
    """
    puntos = crear_recta_offside(H, posicion_defensor)
    imagen = imgplt.imread("futbol/test-fuera-de-juego.png")
    plt.figure(figsize=(8, 8))
    plt.imshow(imagen)

    plt.plot(puntos[:, 0], puntos[:, 1], color="red", linewidth=2)
    plt.scatter(
        posiciones_delanteros[:, 0], posiciones_delanteros[:, 1], c="blue", s=20
    )

    plt.show()


## Ejercicio 5 ##


def proyectarConPose(K, R, t, objPts3D):
    """
    Proyecta puntos 3D sobre la imagen utilizando K[R|t].

    Recibe:
        K: matriz de parámetros intrínsecos.
        R: matriz de rotación.
        t: vector de traslación.
        objPts3D: coordenadas de los puntos del mundo.

    Devuelve:
        proy: coordenadas de los puntos reproyectados.
    """
    Rt = np.hstack((R, np.reshape(t, (3, 1))))
    P = multiplicarMatrices(K, Rt)
    proy = np.zeros((objPts3D.shape[0], 2))
    for i in range(objPts3D.shape[0]):
        p = calcularAx(
            P, np.append(objPts3D[i], 1.0)
        )  # multiplicamos el punto del mundo real por P=K[R t]
        proy[i] = [
            p[0] / p[2],
            p[1] / p[2],
        ]  # agregamos el punto dividiendo por la ultima coord para regresar al valor original
    return proy  # lista de puntos reproyectados


def proyectarConHomografia(H, objPts2D):
    """
    Proyecta puntos del plano sobre la imagen utilizando una homografía H.

    Recibe:
        H: matriz de homografía (3x3).
        objPts2D: coordenadas de los puntos del mundo (n,2).

    Devuelve:
        proy: coordenadas de los puntos reproyectados.
    """
    proy = np.zeros((objPts2D.shape[0], 2))
    for i in range(objPts2D.shape[0]):
        q = calcularAx(
            H, np.append(objPts2D[i], 1.0)
        )  # multiplicamos el punto en el mundo real por la homografía
        proy[i] = [
            q[0] / q[2],
            q[1] / q[2],
        ]  # agregamos el punto dividiendo por la ultima coord para regresar al valor original
    return proy  # lista de puntos reproyectados


def reproyectar(
    imagen,
    imgPts,
    objPts2D=None,
    objPts3D=None,
    H=None,
    K=None,
    R=None,
    t=None,
    titulo="Reproyección de puntos sobre la imagen",
):
    """
    Reproyecta los puntos sobre la imagen utilizando una homografía H o K[R|t] y grafica los resultados.

    Recibe:
        imagen: imagen sobre la que se grafican los puntos.
        imgPts: coordenadas de los puntos originales.
        objPts2D: coordenadas de los puntos del plano.
        objPts3D: coordenadas de los puntos del mundo.
        H: matriz de homografía.
        K: matriz de parámetros intrínsecos.
        R: matriz de rotación.
        t: vector de traslación.
        titulo: título del gráfico.

    Devuelve:
        Muestra la imagen con los puntos originales y reproyectados.
    """
    reproyecciones = {}  # nombre -> (pixeles, color, marcador)
    if H is not None and objPts2D is not None:  # para proyectar usando homografía
        reproyecciones["H"] = (proyectarConHomografia(H, objPts2D), "cyan", "x")
    if (
        K is not None and R is not None and t is not None and objPts3D is not None
    ):  # para proyectar usando la K
        reproyecciones["K[R|t]"] = (proyectarConPose(K, R, t, objPts3D), "red", "+")

    plt.figure(figsize=(12, 8))
    plt.imshow(imagen)
    plt.scatter(
        imgPts[:, 0], imgPts[:, 1], c="yellow", marker="o", label="Puntos originales"
    )

    for nombre, (proy, color, marcador) in reproyecciones.items():
        plt.scatter(
            proy[:, 0],
            proy[:, 1],
            c=color,
            marker=marcador,
            label="Reproyectados con " + nombre,
        )
    plt.legend()
    plt.xlim(0, imagen.shape[1])
    plt.ylim(imagen.shape[0], 0)
    plt.title(titulo)
    plt.show()


def estimarFocal(H, u0, v0):
    """
    Estima la distancia focal f a partir de una homografía H.

    Recibe:
        H: matriz de homografía.
        u0: coordenada horizontal del punto principal.
        v0: coordenada vertical del punto principal.

    Devuelve:
        f: distancia focal.
    """
    c1, c2 = H[:, 0], H[:, 1]
    p1 = np.array([c1[0] - u0 * c1[2], c1[1] - v0 * c1[2]])
    p2 = np.array([c2[0] - u0 * c2[2], c2[1] - v0 * c2[2]])
    z1, z2 = c1[2], c2[2]
    f2_ortog = -productoInterno(p1, p2) / (z1 * z2)
    f2_norma = (productoInterno(p1, p1) - productoInterno(p2, p2)) / (z2**2 - z1**2)

    return np.sqrt((f2_ortog + f2_norma) / 2)


## Ej 5c
def tiempoDesdeNombre(nombre):
    """'img_10_18_47_351.jpg' -> segundos desde las 00:00 (hh_mm_ss_mmm)."""
    base = nombre.split("/")[-1].split(".")[0]  # img_10_18_47_351
    h, m, s, ms = [int(x) for x in base.split("_")[1:5]]
    return 3600 * h + 60 * m + s + ms / 1000


def imagenAMundo(H, pixels):
    """
    Convierte puntos de la imagen a coordenadas del mundo sobre el plano de la calle (Z=0), utilizando H^-1.

    Recibe:
        H: matriz de homografía.
        pixels: coordenadas de los puntos en la imagen.

    Devuelve:
        mundo: coordenadas de los puntos en el mundo real en metros.
    """
    H_inv = inversa(H)
    n = pixels.shape[0]
    mundo = np.zeros((n, 2))
    for i in range(n):
        p = calcularAx(H_inv, np.array([pixels[i, 0], pixels[i, 1], 1.0]))
        mundo[i, 0] = p[0] / p[2]
        mundo[i, 1] = p[1] / p[2]
    return mundo


def velocidades(mundo, tiempos):
    """
    Calcula las velocidades entre frames consecutivos del mundo real.

    Recibe:
        mundo: coordenadas de los puntos en el mundo real en metros.
        tiempos: tiempos correspondientes a cada punto, en segundos.

    Devuelve:
        t_medio: tiempos medios entre cada par de mediciones.
        v: velocidades calculadas en m/s.
    """
    n = mundo.shape[0]
    t_medio = np.zeros(n - 1)
    v = np.zeros(n - 1)
    for i in range(n - 1):
        d = norma(mundo[i + 1] - mundo[i], 2)
        dt = tiempos[i + 1] - tiempos[i]
        v[i] = d / dt
        t_medio[i] = (tiempos[i] + tiempos[i + 1]) / 2
    return t_medio, v


def graficar_velocidades(homografia, nombresFotos, medicionesAgentes, salto=5):
    """
    Convierte los nombres de las capturas a tiempos, mapea los píxeles de cada agente a metros con H^-1 y grafica sus velocidades en km/h.
    Recibe la homografía, la lista nombresFotos, el diccionario medicionesAgentes y el paso salto entre frames.
    No devuelve ningún valor.
    """
    # Capturas ordenadas por tiempo -> instantes en segundos
    tiempos = np.array([tiempoDesdeNombre(n) for n in nombresFotos])
    idx = np.arange(0, len(tiempos), salto)

    plt.figure(figsize=(10, 5))
    for nombre, pix in medicionesAgentes.items():
        mundo = imagenAMundo(homografia, pix)
        t_medio, v = velocidades(mundo[idx], tiempos[idx])
        plt.plot(t_medio - tiempos[0], 3.6 * v, "o-", label=nombre)

    plt.xlabel("tiempo desde la primera captura (s)")
    plt.ylabel("velocidad (km/h)")
    plt.title(
        f"Velocidad de los agentes a lo largo de la secuencia, saltando de a {salto} frames"
    )
    plt.legend()
    plt.grid(True)
    plt.show()


##Ejercicio 6 ##


##Ejercicio 6.b ##
def calculoLambdaMu(I0, J0):
    """
    Obtener lambda y mu a partir de I0 Y J0

    Recibe: vectores I0 y J0 obtenidos mediante mínimos cuadrados.
    Devuelve: los escalares lambda y mu.
    """

    C2 = ((norma(J0, 2)) ** 2 - (norma(I0, 2)) ** 2) - 2j * productoInterno(I0, J0)
    C = C2**0.5

    return (
        C.real,
        C.imag,
    )


##Ejercicio 6.c ##
def calcularSalidaPOSIT(Is, Js, fx, m0, M0):
    """
    Recupera una posible pose de la cámara a partir de Is y Js.

       Recibe:
        Is, Js: vectores.
        fx: distancia focal de la cámara.
        m0: coordenadas 2D.
        M0: coordenadas 3D.
    Devuelve: i, j, k, Z0, R, t.
    """

    Z0 = fx / norma(Is, 2)
    i = Is / norma(Is, 2)
    j = Js / norma(Js, 2)
    k = productoVectorial(i, j)
    R = np.array([i, j, k])
    T = np.array([(Z0 / fx) * m0[0], (Z0 / fx) * m0[1], Z0])

    t = T - calcularAx(R, M0)
    ## De la ecuacion 1, tenemos que [Xi,Yi, Zi] = R* Mi + t
    ## Si usamos M0 => [X0,Y0, Z0] = R* M0 + t
    ## Y T = [X0,Y0, Z0] => T = R* M0 + t
    return i, j, k, Z0, R, t


## Ejercicio 6.d ##
def evaluarPose(R, t, obj_vecs, img_vecs, K):
    """
    Evalúa una pose reproyectando los puntos 3D en la imagen.

    Solo considera válidos los puntos con profundidad positiva.
    Calcula el RMS.

    Recibe:
        R: matriz de rotación.
        t: vector de traslación.
        obj_vecs: coordenadas 3D de los puntos.
        img_vecs: coordenadas 2D de los puntos en la imagen.
        K: matriz de parámetros de la cámara.
    Devuelve: cantidad de puntos válidos y error RMS.
    """

    rms = 0
    obj_validos = 0
    for i in range(len(obj_vecs)):
        M_i = obj_vecs[i]
        P_cam = calcularAx(R, M_i) + t  ## (Xi,Yi,Zi)= Pcam = R*M_i + t ecuacion 1

        if P_cam[2] > 0:
            obj_validos = obj_validos + 1
            proyeccion = calcularAx(K, P_cam)  ## Lambda * (ui, vi , 1) = K * (Xi,Yi,Zi)

            ui = (
                proyeccion[0] / proyeccion[2]
            )  ## (ui, vi , 1) = (K * (Xi,Yi,Zi) ) / lambda
            vi = (
                proyeccion[1] / proyeccion[2]
            )  ## (ui, vi , 1) = (K * (Xi,Yi,Zi) ) / lambda
            pos_estimada = np.array([ui, vi])

            rms = rms + norma((img_vecs[i] - pos_estimada), 2) ** 2

    if obj_validos > 0:
        rms = (rms / obj_validos) ** 0.5
    else:
        rms = float("inf")

    return obj_validos, rms


##Ejercicio 6.e ##
def aplicarPOSIT(obj_vecs, img_vecs, K, MaxIt, atol):
    """
    Aplica iterativamente POSIT para estimar la pose de la cámara.

    Recibe:
        obj_vecs: coordenadas 3D.
        img_vecs: coordenadas 2D.
        K: matriz de parámetros intrínsecos.
        MaxIt: cantidad máxima de iteraciones.
        atol: tolerancia para la convergencia.

    Devuelve: matriz de rotación R y vector de traslación t.
    """

    n_puntos = len(obj_vecs)
    M0 = obj_vecs[0]
    m0 = img_vecs[0] - K[:2, 2]
    fx = K[0, 0]

    A = obj_vecs[1:] - obj_vecs[0]
    A_pinv = calcularInvSVD(A)

    eps = np.zeros(n_puntos)
    rms_anterior = None

    normal = np.array([0, 0, 1])

    for iteracion in range(MaxIt):
        bu = (img_vecs[1:, 0] - K[0, 2]) * (1 + eps[1:]) - m0[0]
        bv = (img_vecs[1:, 1] - K[1, 2]) * (1 + eps[1:]) - m0[1]

        I0 = calcularAx(A_pinv, bu)
        J0 = calcularAx(A_pinv, bv)

        lam, mu = calculoLambdaMu(I0, J0)

        I1 = I0 + lam * normal
        I2 = I0 - lam * normal
        J1 = J0 + mu * normal
        J2 = J0 - mu * normal

        _, _, _, Z01, R1, t1 = calcularSalidaPOSIT(I1, J1, fx, m0, M0)
        _, _, _, Z02, R2, t2 = calcularSalidaPOSIT(I2, J2, fx, m0, M0)

        validos1, rms1 = evaluarPose(R1, t1, obj_vecs, img_vecs, K)
        validos2, rms2 = evaluarPose(R2, t2, obj_vecs, img_vecs, K)

        if validos1 == n_puntos and validos2 == n_puntos:
            if rms1 < rms2:
                R, t, Z0, rms_actual = R1, t1, Z01, rms1
            else:
                R, t, Z0, rms_actual = R2, t2, Z02, rms2

        elif validos1 == n_puntos:
            R, t, Z0, rms_actual = R1, t1, Z01, rms1

        elif validos2 == n_puntos:
            R, t, Z0, rms_actual = R2, t2, Z02, rms2

        # se comunica al usuario que no se encontró pose válida
        else:
            raise RuntimeError(
                f"POSIT no encontró una pose válida en la iteración {iteracion + 1}."
            )

        if rms_anterior is not None:
            diferenciaRMS = abs(rms_actual - rms_anterior)

            if diferenciaRMS < atol:
                break

        rms_anterior = rms_actual

        k = R[2, :]
        eps[1:] = calcularAx(A, k) / Z0

    return R, t
