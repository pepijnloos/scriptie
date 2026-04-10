import random
import matplotlib.pyplot as plt

def payofftabel(actieA, actieB):
    if actieA == 'C' and actieB == 'C':
        return 3, 3
    elif actieA == 'C' and actieB == 'D':
        return 0, 5
    elif actieA == 'D' and actieB == 'C':
        return 5, 0
    else:
        return 1, 1

class RandomAgent:
    def choose_action(self, state=None):
        return random.choice(['C', 'D'])

    def update(self, state, action, reward, next_state):
        pass

class QLearningAgent:
    def __init__(self, epsilon=0.3, gamma=0.7, alpha=0.5):
        self.Q = {
            'START': {'C': 0.0, 'D': 0.0},
            'C': {'C': 0.0, 'D': 0.0},
            'D': {'C': 0.0, 'D': 0.0}
        }
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(['C', 'D'])

        qC = self.Q[state]['C']
        qD = self.Q[state]['D']

        if qC == qD:
            return random.choice(['C', 'D'])
        return 'C' if qC > qD else 'D'

    def update(self, state, action, reward, next_state):
        current_q = self.Q[state][action]
        max_next_q = max(self.Q[next_state]['C'], self.Q[next_state]['D'])
        target = reward + self.gamma * max_next_q
        self.Q[state][action] = current_q + self.alpha * (target - current_q)


def run_game(agentA, agentB, rounds=1000):
    scoreA = 0
    scoreB = 0
    historyA = []
    historyB = []
    payoffA = []
    payoffB = []

    prevA = 'START'
    prevB = 'START'

    for _ in range(rounds):
        stateA = prevB
        stateB = prevA

        actieA = agentA.choose_action(stateA)
        actieB = agentB.choose_action(stateB)

        payA, payB = payofftabel(actieA, actieB)

        historyA.append(actieA)
        historyB.append(actieB)
        payoffA.append(payA)
        payoffB.append(payB)

        scoreA += payA
        scoreB += payB

        agentA.update(stateA, actieA, payA, actieB)
        agentB.update(stateB, actieB, payB, actieA)

        prevA = actieA
        prevB = actieB

    return scoreA, scoreB, historyA, historyB, payoffA, payoffB


def analyse(scoreA, scoreB, historyA, historyB):
    rounds = len(historyA)
    laatste = int(0.2 * rounds)

    coopA = historyA.count('C') / rounds
    coopB = historyB.count('C') / rounds

    coopA_laatste = historyA[-laatste:].count('C') / laatste
    coopB_laatste = historyB[-laatste:].count('C') / laatste

    defectA_laatste = historyA[-laatste:].count('D') / laatste
    defectB_laatste = historyB[-laatste:].count('D') / laatste

    convergentie = defectA_laatste > 0.5 and defectB_laatste > 0.5

    print("gemiddelde score A:", round(scoreA / rounds, 3))
    print("gemiddelde score B:", round(scoreB / rounds, 3))
    print("totale cooperatie A:", round(coopA, 3))
    print("totale cooperatie B:", round(coopB, 3))
    print("cooperatie A laatste 20%:", round(coopA_laatste, 3))
    print("cooperatie B laatste 20%:", round(coopB_laatste, 3))
    print("convergentie:", "Ja" if convergentie else "Nee")
    print()


def plot_cooperation(historyA, historyB, titel, labelA, labelB):
    coopA = []
    coopB = []
    x = []

    countA = 0
    countB = 0

    for i in range(len(historyA)):
        if historyA[i] == 'C':
            countA += 1
        if historyB[i] == 'C':
            countB += 1

        coopA.append(countA / (i + 1))
        coopB.append(countB / (i + 1))
        x.append(i + 1)

    plt.figure()
    plt.plot(x, coopA, label=labelA)
    plt.plot(x, coopB, label=labelB)
    plt.xlabel("Iteratie")
    plt.ylabel("Cumulatieve gemiddelde coöperatie")
    plt.title(titel)
    plt.legend(title="Agent type")
    plt.show()


def plot_payoff(payoffA, payoffB, titel, labelA, labelB):
    avgA = []
    avgB = []
    x = []

    totalA = 0
    totalB = 0

    for i in range(len(payoffA)):
        totalA += payoffA[i]
        totalB += payoffB[i]

        avgA.append(totalA / (i + 1))
        avgB.append(totalB / (i + 1))
        x.append(i + 1)

    plt.figure()
    plt.plot(x, avgA, label=labelA)
    plt.plot(x, avgB, label=labelB)
    plt.xlabel("Iteratie")
    plt.ylabel("Cumulatieve gemiddelde payoff")
    plt.title(titel)
    plt.legend(title="Agent type")
    plt.show()


random.seed(42)
rounds = 1000

# Random vs Random
print("Random vs Random")
agentA = RandomAgent()
agentB = RandomAgent()
scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)
analyse(scoreA, scoreB, historyA, historyB)
plot_cooperation(historyA, historyB, "Random vs Random", "Random", "Random")

# Random vs Q-learning
print("Random vs Q-learning")
agentA = RandomAgent()
agentB = QLearningAgent()
scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)
analyse(scoreA, scoreB, historyA, historyB)
plot_cooperation(historyA, historyB, "Random vs Q-learning", "Random", "Q-learning")
plot_payoff(payoffA, payoffB, "Payoff - Random vs Q-learning", "Random", "Q-learning")
print("\nEpsilon analyse")

for epsilon in [0.1, 0.5]:
    agentA = RandomAgent()
    agentB = QLearningAgent(epsilon=epsilon, gamma=0.7, alpha=0.5)

    scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)

    coop = historyB.count('C') / len(historyB)

    print("epsilon:", epsilon,
          "| score Q-agent:", round(scoreB / rounds, 3),
          "| cooperatie:", round(coop, 3))
    
print("\nGamma analyse")

for gamma in [0.5, 0.9]:
    agentA = RandomAgent()
    agentB = QLearningAgent(epsilon=0.3, gamma=gamma, alpha=0.5)

    scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)

    coop = historyB.count('C') / len(historyB)

    print("gamma:", gamma,
          "| score Q-agent:", round(scoreB / rounds, 3),
          "| cooperatie:", round(coop, 3))
    
print("\nAlpha analyse")

for alpha in [0.1, 0.9]:
    agentA = RandomAgent()
    agentB = QLearningAgent(epsilon=0.3, gamma=0.7, alpha=alpha)

    scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)

    coop = historyB.count('C') / len(historyB)

    print("alpha:", alpha,
          "| score Q-agent:", round(scoreB / rounds, 3),
          "| cooperatie:", round(coop, 3))

# Q-learning vs Q-learning
print("Q-learning vs Q-learning")
agentA = QLearningAgent()
agentB = QLearningAgent()
scoreA, scoreB, historyA, historyB, payoffA, payoffB = run_game(agentA, agentB, rounds)
analyse(scoreA, scoreB, historyA, historyB)
plot_cooperation(historyA, historyB, "Q-learning vs Q-learning", "Q-learning", "Q-learning")
plot_payoff(payoffA, payoffB, "Payoff - Q-learning vs Q-learning", "Q-learning", "Q-learning")