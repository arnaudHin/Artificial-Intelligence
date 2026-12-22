# Apprentissage par renforcement — de la théorie aux mathématiques

## 1. L'idée fondamentale

L’apprentissage par renforcement (*Reinforcement Learning*, ou RL) est une branche du machine learning dans laquelle un agent apprend à prendre des décisions en interagissant avec un environnement.

Contrairement à l’apprentissage supervisé, on ne fournit pas à l’agent une collection d’exemples accompagnés de la bonne réponse. On lui donne plutôt un objectif, un environnement et un signal de récompense. Il essaie des actions, observe leurs conséquences et améliore progressivement sa stratégie.

Imaginons un robot qui doit traverser une pièce :

- avancer vers l’objectif peut rapporter une récompense positive ;
- heurter un obstacle peut entraîner une pénalité ;
- atteindre la destination peut rapporter une récompense importante.

Le robot doit apprendre à choisir des actions qui maximisent non seulement la récompense immédiate, mais aussi les récompenses qu’il pourra obtenir plus tard.

Les trois éléments intuitifs sont donc :

1. **Agent** : l’entité qui prend les décisions et apprend.
2. **Environnement** : le système avec lequel l’agent interagit.
3. **Récompense** (*reward*) : le signal numérique qui évalue les conséquences des interactions.

## 2. Formalisation : le processus de décision markovien

La plupart des problèmes classiques de RL sont formalisés par un *Markov Decision Process* (MDP), défini par le quintuplet :

\[
\mathcal M=(S,A,P,R,\gamma)
\]

| Élément | Signification |
|---|---|
| \(S\) | Ensemble des états possibles |
| \(A\) | Ensemble des actions possibles |
| \(P\) | Dynamique de transition |
| \(R\) | Fonction de récompense |
| \(\gamma\) | Facteur d’actualisation |

### 2.1. L’état : \(s_t\)

L’état décrit la situation de l’environnement à l’instant \(t\).

Pour un robot, on pourrait par exemple définir :

\[
s_t =
\begin{bmatrix}
x_t & y_t & v_{x,t} & v_{y,t}
\end{bmatrix}^{\mathsf T}
\]

L’état contient alors sa position et sa vitesse. Dans d’autres applications, il peut s’agir d’une image, d’un ensemble de mesures, d’une matrice ou d’une représentation latente produite par un réseau neuronal.

La propriété de Markov signifie que, conditionnellement à l’état présent et à l’action présente, le passé n’apporte pas d’information supplémentaire sur l’état futur :

\[
P(s_{t+1}\mid s_t,a_t,s_{t-1},a_{t-1},\ldots)
=
P(s_{t+1}\mid s_t,a_t)
\]

Cette propriété dépend de la définition choisie pour l’état : celui-ci doit contenir suffisamment d’information pour rendre la dynamique markovienne.

### 2.2. L’action : \(a_t\)

L’action est la décision prise par l’agent.

Dans un environnement discret :

\[
a_t\in\{\text{gauche},\text{droite},\text{avancer},\text{reculer}\}
\]

Dans un système de contrôle continu, elle pourrait être un vecteur de forces ou de commandes :

\[
a_t =
\begin{bmatrix}
F_x & F_y
\end{bmatrix}^{\mathsf T}
\]

### 2.3. La dynamique : \(P\)

La dynamique décrit la transition entre les états :

\[
P(s'\mid s,a)
=
\Pr(s_{t+1}=s'\mid s_t=s,a_t=a)
\]

Elle donne la probabilité d’atteindre l’état \(s'\), sachant que l’agent se trouve dans l’état \(s\) et choisit l’action \(a\).

Dans un environnement déterministe, on peut écrire :

\[
s_{t+1}=f(s_t,a_t)
\]

Dans un environnement stochastique, la transition est une distribution de probabilité. Le bruit, les perturbations ou l’incertitude des capteurs peuvent notamment rendre l’évolution aléatoire.

### 2.4. La récompense : \(R\)

La récompense évalue une transition. Une convention fréquente consiste à écrire :

\[
R(s,a,s')
=
\mathbb E[r_{t+1}\mid s_t=s,a_t=a,s_{t+1}=s']
\]

La récompense est un signal local : elle ne mesure pas nécessairement la qualité globale d’une décision. Une action peut être pénalisante immédiatement tout en étant très utile pour atteindre un objectif à long terme.

### 2.5. Le facteur d’actualisation : \(\gamma\)

Le facteur d’actualisation vérifie généralement :

\[
0\leq\gamma<1
\]

Il détermine l’importance accordée aux récompenses futures. Une valeur proche de zéro privilégie les récompenses immédiates ; une valeur proche de un donne davantage de poids au long terme.

Pour les tâches à horizon fini, on peut aussi utiliser \(\gamma=1\), sous des conditions appropriées.

## 3. L’objectif : maximiser le retour cumulé

On définit le retour (*return*) à partir de l’instant \(t\) par :

\[
\boxed{
G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k+1}
}
\]

L’objectif de l’agent est de trouver une politique qui maximise l’espérance de ce retour :

\[
\boxed{
\max_{\pi}\;J(\pi)
=
\max_{\pi}\;\mathbb E_{\pi}[G_0]
}
\]

La **politique** (*policy*) est la stratégie de décision de l’agent. Une politique stochastique associe à chaque état une distribution sur les actions :

\[
\pi(a\mid s)
=
\Pr(a_t=a\mid s_t=s)
\]

Une politique déterministe peut s’écrire :

\[
a_t=\pi(s_t)
\]

Le problème fondamental du RL consiste donc à trouver une politique optimale qui maximise l’espérance des récompenses cumulées.

## 4. Les fonctions de valeur

Les fonctions de valeur permettent d’estimer l’intérêt d’un état ou d’une action en tenant compte des récompenses futures.

### 4.1. Fonction de valeur d’état : \(V^\pi(s)\)

La fonction de valeur d’état mesure le retour espéré si l’agent commence dans l’état \(s\), puis suit la politique \(\pi\) :

\[
\boxed{
V^\pi(s)=
\mathbb E_\pi[G_t\mid s_t=s]
}
\]

On peut l’interpréter comme la qualité à long terme d’un état lorsque l’agent suit une politique donnée.

### 4.2. Fonction de valeur action-état : \(Q^\pi(s,a)\)

La fonction Q mesure le retour espéré si l’agent commence dans l’état \(s\), choisit d’abord l’action \(a\), puis suit la politique \(\pi\) :

\[
\boxed{
Q^\pi(s,a)=
\mathbb E_\pi[G_t\mid s_t=s,a_t=a]
}
\]

La distinction est importante :

- \(V^\pi(s)\) évalue un état ;
- \(Q^\pi(s,a)\) évalue une action dans un état.

La fonction Q permet ainsi de comparer les actions disponibles dans une situation donnée.

## 5. L’équation de Bellman

L’idée centrale de Bellman est qu’une valeur peut être décomposée en deux parties : la récompense immédiate et la valeur future.

Pour une politique \(\pi\), l’équation de Bellman pour la fonction d’état est :

\[
\boxed{
V^\pi(s)=
\mathbb E_\pi[
r_{t+1}+\gamma V^\pi(s_{t+1})
\mid s_t=s
]
}
\]

La valeur d’un état est donc égale à la récompense immédiate espérée, plus la valeur actualisée de l’état suivant.

Pour la fonction Q :

\[
Q^\pi(s,a)=
\mathbb E\left[
r_{t+1}+\gamma
\sum_{a'}\pi(a'\mid s_{t+1})Q^\pi(s_{t+1},a')
\mid s_t=s,a_t=a
\right]
\]

Cette relation récursive est fondamentale : elle transforme un problème de récompenses cumulées dans le temps en une relation entre l’état présent et les états suivants.

### 5.1. Équation de Bellman optimale

On définit les fonctions de valeur optimales :

\[
V^*(s)=\max_\pi V^\pi(s)
\]

\[
Q^*(s,a)=\max_\pi Q^\pi(s,a)
\]

L’équation de Bellman optimale pour Q s’écrit :

\[
\boxed{
Q^*(s,a)=
\mathbb E_{s',r}\left[
r+\gamma\max_{a'}Q^*(s',a')
\mid s,a
\right]
}
\]

Elle exprime qu’une action optimale maximise la somme de la récompense immédiate et de la meilleure valeur future accessible.

Dans un MDP fini avec les hypothèses usuelles, cette équation caractérise la fonction Q optimale. Une politique optimale peut ensuite être obtenue en choisissant une action maximisant Q dans chaque état.

## 6. Apprendre à partir de l’expérience : Q-Learning

Dans un problème réel, on ne connaît généralement pas parfaitement la dynamique \(P\). On ne peut donc pas toujours calculer directement les fonctions de valeur.

Le Q-Learning apprend une approximation de \(Q^*\) à partir des transitions observées.

Sa règle de mise à jour est :

\[
\boxed{
Q(s,a)\leftarrow Q(s,a)+
\alpha\left[
r+\gamma\max_{a'}Q(s',a')-Q(s,a)
\right]
}
\]

où :

- \(Q(s,a)\) est l’estimation actuelle ;
- \(r+\gamma\max_{a'}Q(s',a')\) est la cible de mise à jour ;
- \(\alpha\) est le taux d’apprentissage (*learning rate*) ;
- \(s'\) est l’état observé après l’action.

On définit l’erreur de différence temporelle (*Temporal Difference Error*) :

\[
\delta =
r+\gamma\max_{a'}Q(s',a')-Q(s,a)
\]

La mise à jour devient simplement :

\[
Q_{\mathrm{new}}=Q_{\mathrm{old}}+\alpha\delta
\]

### 6.1. Exemple numérique

Supposons :

\[
Q(s,a)=10,\quad r=5,\quad
\gamma=0.9,\quad
\max_{a'}Q(s',a')=20
\]

et \(\alpha=0.1\).

La cible vaut :

\[
y=5+0.9\times20=23
\]

L’erreur temporelle vaut :

\[
\delta=23-10=13
\]

La nouvelle estimation est :

\[
Q_{\mathrm{new}}=10+0.1\times13
=\boxed{11.3}
\]

L’agent corrige ainsi progressivement ses estimations à mesure qu’il accumule des expériences.

## 7. Exploration et exploitation

Une difficulté apparaît immédiatement : si l’agent choisit toujours l’action qui possède la meilleure valeur Q connue, il risque de ne jamais découvrir une action encore meilleure.

Il faut donc arbitrer entre :

- **Exploitation** : choisir la meilleure action connue ;
- **Exploration** : tester des actions moins connues pour découvrir leurs conséquences.

Une stratégie simple est la politique *epsilon-greedy* :

\[
a_t=
\begin{cases}
\text{action aléatoire} & \text{avec probabilité }\epsilon\\
\arg\max_a Q(s_t,a) & \text{avec probabilité }1-\epsilon
\end{cases}
\]

On peut diminuer progressivement \(\epsilon\) au cours de l’apprentissage, afin de passer d’une exploration importante à une exploitation plus fréquente.

## 8. Deep Reinforcement Learning

Le Q-Learning tabulaire suppose qu’il est possible de stocker une valeur pour chaque couple état-action. Cette approche devient impraticable lorsque l’espace des états est immense ou continu.

On peut alors approximer la fonction Q avec un réseau neuronal :

\[
Q(s,a;\theta)\approx Q^*(s,a)
\]

où \(\theta\) représente les paramètres du réseau.

Le réseau est entraîné en minimisant une fonction de perte, par exemple :

\[
\boxed{
\mathcal L(\theta)=
\mathbb E\left[
\left(y-Q(s,a;\theta)\right)^2
\right]
}
\]

avec une cible :

\[
y=r+\gamma\max_{a'}Q(s',a';\theta^-)
\]

Les paramètres \(\theta^-\) appartiennent à un réseau cible (*target network*), distinct du réseau principal et mis à jour périodiquement ou progressivement.

C’est le principe du **Deep Q-Network (DQN)**.

Deux techniques importantes contribuent à stabiliser l’apprentissage :

- **Experience Replay** : les transitions passées sont stockées dans une mémoire et réutilisées pour entraîner le réseau sur des mini-lots. Cela réduit les corrélations entre observations successives.
- **Target Network** : un réseau cible fournit les valeurs utilisées dans les cibles d’apprentissage, ce qui évite que celles-ci changent à chaque mise à jour du réseau principal.

## 9. Policy Gradient : apprendre directement la politique

Une autre famille d’algorithmes n’apprend pas nécessairement une fonction Q pour sélectionner ensuite une action. Elle optimise directement la politique.

On paramètre une politique stochastique par un réseau neuronal :

\[
\pi_\theta(a\mid s)
\]

L’objectif est de maximiser le retour espéré :

\[
J(\theta)=\mathbb E_{\pi_\theta}[G_0]
\]

Le théorème du *Policy Gradient* donne notamment :

\[
\boxed{
\nabla_\theta J(\theta)=
\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(a\mid s)
Q^{\pi_\theta}(s,a)
\right]
}
\]

Cette équation indique comment modifier les paramètres du réseau pour augmenter l’espérance du retour. Intuitivement, les actions associées à de bons retours deviennent plus probables.

### 9.1. Fonction Advantage

On définit l’avantage (*advantage*) par :

\[
\boxed{
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
}
\]

Il mesure si une action est meilleure ou moins bonne que ce que la politique pouvait attendre en moyenne dans l’état considéré.

- Si \(A^\pi(s,a)>0\), l’action a été meilleure que la référence ;
- si \(A^\pi(s,a)<0\), elle a été moins bonne.

L’utilisation de l’avantage permet notamment de réduire la variance des estimations du gradient.

Ces idées sont au cœur des méthodes *Actor-Critic* et d’algorithmes tels que PPO et A2C.

## 10. Grandes familles d’algorithmes

| Algorithme | Principe | Famille |
|---|---|---|
| Q-Learning | Apprend une table de valeurs Q | Value-based, off-policy |
| DQN | Approxime Q par un réseau neuronal | Value-based, off-policy |
| REINFORCE | Optimise directement la politique à partir des retours | Policy-based, on-policy |
| A2C | Combine un acteur et un critique | Actor-Critic, on-policy |
| PPO | Optimise la politique en limitant l’amplitude des mises à jour | Actor-Critic, on-policy |
| SAC | Apprend une politique stochastique en maximisant récompense et entropie | Actor-Critic, off-policy |
| TD3 | Méthode actor-critic pour les actions continues, avec plusieurs mécanismes de stabilisation | Actor-Critic, off-policy |

Les catégories *on-policy* et *off-policy* décrivent notamment si l’algorithme apprend à partir des données produites par la politique qu’il est en train d’optimiser, ou s’il peut réutiliser des données issues d’une autre politique.

## 11. Pourquoi le RL est-il difficile ?

### 11.1. Le problème est temporel

Une décision modifie l’environnement et donc les données que l’agent observera ensuite. Les observations ne sont généralement pas indépendantes et identiquement distribuées.

### 11.2. Les récompenses peuvent être retardées

Une action peut ne produire aucune récompense immédiate, tout en étant indispensable à l’obtention d’une récompense importante plus tard. Il faut donc attribuer du crédit aux décisions passées (*credit assignment*).

### 11.3. L’exploration modifie les données

L’agent apprend à partir des états qu’il visite lui-même. Une politique trop limitée peut l’empêcher de découvrir des régions importantes de l’espace des états.

### 11.4. L’optimisation peut être instable

Les estimations de valeur et les politiques évoluent simultanément. Dans les méthodes avec approximation par réseau neuronal, les erreurs sur les cibles peuvent se propager et amplifier l’instabilité.

C’est notamment pour ces raisons que les méthodes modernes utilisent des mécanismes comme les réseaux cibles, les fonctions d’avantage, les buffers de replay et les contraintes sur les mises à jour de politique.

## 12. Parcours conseillé pour maîtriser les mathématiques du RL

Pour aller au-delà de l’intuition et comprendre les algorithmes en profondeur, voici une progression naturelle :

1. **MDP et probabilités** : chaînes et processus de Markov, probabilités conditionnelles, espérance, variables aléatoires et processus stochastiques.
2. **Programmation dynamique** : équations de Bellman, *Value Iteration*, *Policy Iteration* et contractions.
3. **Temporal Difference Learning** : Monte Carlo, TD(0), TD(λ), Q-Learning et SARSA.
4. **Optimisation et réseaux neuronaux** : gradient stochastique, *Policy Gradient*, avantage et *Actor-Critic*.
5. **RL moderne** : PPO, SAC, TD3, *Model-Based RL* et *Offline RL*.

## 13. Références pour approfondir

- **Richard S. Sutton et Andrew G. Barto — _Reinforcement Learning: An Introduction_** : ouvrage de référence sur les fondements du RL. La deuxième édition est disponible gratuitement sur le site de l’un des auteurs : https://incompleteideas.net/book/the-book-2nd.html
- **David Silver — Reinforcement Learning Course** : cours vidéo et supports de cours qui développent les bases mathématiques et les principaux algorithmes : https://www.davidsilver.uk/teaching/
- **OpenAI — Spinning Up in Deep RL** : ressource pédagogique orientée vers les algorithmes modernes et leur implémentation : https://spinningup.openai.com/

## 14. Une approche pratique pour relier RL et systèmes dynamiques

Un bon exercice consiste à partir d’un système dynamique dont les équations physiques sont connues, puis à apprendre une politique de contrôle.

On peut construire le projet progressivement :

1. Définir les variables d’état, les commandes et les équations de transition.
2. Construire le MDP et définir une fonction de récompense cohérente avec l’objectif physique.
3. Résoudre un petit problème discret pour vérifier la formulation et comprendre Bellman.
4. Implémenter Q-Learning et observer l’évolution de la politique.
5. Passer à un système continu et comparer une méthode *Policy Gradient* avec PPO.

Cette démarche permet de relier le RL à l’optimisation, aux systèmes dynamiques, au contrôle et au calcul scientifique.
