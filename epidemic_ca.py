import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class EpidemicCellularAutomaton:
    def __init__(self, rows=50, cols=50, neighborhood_type='moore', 
                 v=0.6, epsilon=0.4, omega=0.0, vaccination_start=16):
        """
        Inicializa o autômato celular para simulação de epidemias (Modelo SIR).
        """
        self.rows = rows
        self.cols = cols
        self.neighborhood_type = neighborhood_type.lower()
        self.v = v
        self.epsilon = epsilon
        self.omega = omega
        self.vaccination_start = vaccination_start
        
        # Inicialização das frações S, I, R para cada célula
        self.S = np.ones((rows, cols), dtype=float)
        self.I = np.zeros((rows, cols), dtype=float)
        self.R = np.zeros((rows, cols), dtype=float)
        
        # População total por célula (N_ij = 100 padrão do artigo)
        self.N = np.ones((rows, cols), dtype=float) * 100.0
        
        # Fatores de movimento (m) e conexão (c)
        self.m = np.ones((rows, cols), dtype=float) * 0.5  
        self.c = np.ones((rows, cols), dtype=float) * 1.0  
        
        self.t = 0

    def infect_cell(self, i, j, initial_i_fraction=0.3):
        """Define o foco inicial da infecção."""
        self.I[i, j] = initial_i_fraction
        self.S[i, j] = 1.0 - initial_i_fraction
        self.R[i, j] = 0.0

    def get_neighbors(self, i, j):
        """Retorna os vizinhos considerando condições de contorno nulas."""
        neighbors = []
        if self.neighborhood_type == 'von_neumann':
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        else: # Moore
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), 
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]
            
        for dr, dc in offsets:
            ni, nj = i + dr, j + dc
            if 0 <= ni < self.rows and 0 <= nj < self.cols:
                neighbors.append((ni, nj))
        return neighbors

    def discretize(self, arr):
        """Aplica a discretização [100 * x] / 100 exigida no artigo."""
        return np.round(arr * 100) / 100

    def step(self):
        """Executa um passo de tempo evolutivo utilizando as equações do artigo."""
        next_S = np.copy(self.S)
        next_I = np.copy(self.I)
        next_R = np.copy(self.R)
        
        current_omega = self.omega if self.t >= self.vaccination_start else 0.0

        for i in range(self.rows):
            for j in range(self.cols):
                neighbor_sum = 0.0
                neighbors = self.get_neighbors(i, j)
                
                for ni, nj in neighbors:
                    mu = self.c[ni, nj] * self.m[ni, nj] * self.v
                    term = (self.N[ni, nj] / self.N[i, j]) * mu * self.I[ni, nj]
                    neighbor_sum += term
                
                s_prev = self.S[i, j]
                i_prev = self.I[i, j]
                r_prev = self.R[i, j]
                
                # Equações 17, 18 e 19 do Artigo
                next_I[i, j] = (1 - self.epsilon) * i_prev + self.v * s_prev * i_prev + s_prev * neighbor_sum
                next_S[i, j] = s_prev - current_omega * s_prev - self.v * s_prev * i_prev - s_prev * neighbor_sum
                next_R[i, j] = r_prev + self.epsilon * i_prev + current_omega * s_prev
                
                # Clips preventivos de segurança numérica
                next_I[i, j] = np.clip(next_I[i, j], 0.0, 1.0)
                next_S[i, j] = np.clip(next_S[i, j], 0.0, 1.0)
                next_R[i, j] = np.clip(next_R[i, j], 0.0, 1.0)
                
        self.I = self.discretize(next_I)
        self.R = self.discretize(next_R)
        self.S = np.clip(1.0 - self.I - self.R, 0.0, 1.0)
        
        self.t += 1

# --- Configuração da Animação em Tempo Real ---

# Instancia o autômato conforme os parâmetros comuns do artigo
ca = EpidemicCellularAutomaton(rows=50, cols=50, neighborhood_type='moore', v=0.6, epsilon=0.4)
ca.infect_cell(25, 25, initial_i_fraction=0.4) # Foco de infecção central

# Prepara a figura do Matplotlib com dois subplots (Gráfico SIR + Mapa do Autômato)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Subplot 1: Mapa do autômato (Fração de infectados na malha)
# Usamos o colormap 'Reds' para destacar a concentração de doentes
im = ax1.imshow(ca.I, cmap='Reds', vmin=0.0, vmax=1.0, origin='lower')
ax1.set_title("Propagação Espacial da Epidemia (Infectados)")
fig.colorbar(im, ax=ax1, label='Proporção de Infectados na Célula')

# Subplot 2: Evolução temporal clássica (Gráfico de linhas igual ao artigo)
time_steps = []
history_S, history_I, history_R = [], [], []

line_s, = ax2.plot([], [], label='Suscetíveis (S)', color='blue')
line_i, = ax2.plot([], [], label='Infectados (I)', color='red')
line_r, = ax2.plot([], [], label='Recuperados (R)', color='green')

ax2.set_xlim(0, 35)
ax2.set_ylim(0, 250000) # População total máxima (50 * 50 * 100)
ax2.set_title("Curva Epidemiológica Global (SIR)")
ax2.set_xlabel("Passos de Tempo")
ax2.set_ylabel("Nº Absoluto de Indivíduos")
ax2.legend()
ax2.grid(True)

def update(frame):
    """Função chamada a cada iteração para atualizar os plots."""
    # Registra os dados agregados atuais
    time_steps.append(ca.t)
    history_S.append(np.sum(ca.S * ca.N))
    history_I.append(np.sum(ca.I * ca.N))
    history_R.append(np.sum(ca.R * ca.N))
    
    # Atualiza a imagem da matriz de autômatos
    im.set_array(ca.I)
    ax1.set_title(f"Propagação Espacial - Passo {ca.t}")
    
    # Atualiza as linhas do gráfico temporal
    line_s.set_data(time_steps, history_S)
    line_i.set_data(time_steps, history_I)
    line_r.set_data(time_steps, history_R)
    
    # Avança o autômato para o próximo passo
    ca.step()
    
    return [im, line_s, line_i, line_r]

# Cria a animação interativa (intervalo de 250ms por passo de tempo)
ani = FuncAnimation(fig, update, frames=35, blit=False, repeat=False, interval=250)

plt.tight_layout()
plt.show()