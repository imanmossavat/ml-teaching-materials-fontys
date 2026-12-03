# H5 · Monte Carlo: by hand, then in code, then on your own MDP

*Required, not graded. About 2 hours. Bring your work to the next session. Read the note* [Monte Carlo: learning values from episodes](../notes/monte-carlo.pdf) *first.*

You get one file, `monte_carlo.py`. It holds the **morning commute** from the note, about 60 lines of Monte Carlo,
and a small **printer** example for Part D. Read the file before you run it.

**The commute** (γ = 1, reward = minus the minutes, policy: always take the bus).
Home: walk to the stop (−5). Stop (−2): the bus is there with probability 0.8 → Bus, otherwise → Wait.
Wait: 10 minutes (−10); then the bus has come with probability 0.5 → Bus, otherwise stay in Wait.
Bus: ride (−20), but with probability 0.05 a traffic jam (−80). Bike (−25): only if you choose to bike; the policy never does.

---

## Part A · By hand (everyone, on paper, 45 min)

**A1. Four mornings.** The log (state, reward):
E1: Home −5, Stop −2, Bus −20 · E2: Home −5, Stop −2, Wait −10, Bus −20 ·
E3: Home −5, Stop −2, Wait −10, Wait −10, Bus −20 · E4: Home −5, Stop −2, Bus −80.
(a) The return from Home in each morning. (b) The Monte Carlo estimates of V(Home) and V(Bus).
(c) Wait appears twice in E3: give the first-visit and the every-visit estimate of V(Wait).
(d) The true V(Home) is −34. Why is your estimate so far off?

> Self-check: (a) −27, −37, −47, −87. (b) −49.5 and −35. (c) −35 and −33.33.

**A2. Step by step.** The returns from Bus arrive in the order −20, −20, −20, −80. Start with V(Bus) = 0.
(a) Update with α = 1/N. Show that you end at the sample mean. (b) Update with α = 0.5, then with α = 0.1.
(c) The true value is −23. One sentence for each of the three results.

> Self-check: (a) ends at −35. (b) α = 0.5 ends at −48.75; α = 0.1 ends at −12.88.

**A3. How many mornings?** The SD of the return from Bus is about 13 minutes, from Wait about 19. Wait is visited in 20% of the mornings.
(a) After 100 mornings: the 95% half-width for V(Bus). (b) How many mornings for half that width?
(c) After 100 mornings: about how many returns do you have from Wait, and what is its half-width? (d) Give two reasons why Wait is the hardest state.

> Self-check: (a) 2.55. (b) 400. (c) about 20 returns; 8.33.

**A4. The state you never see.** (a) After 10,000 mornings, what is the Monte Carlo estimate of V(Bike)?
(b) Is biking better than the bus? What can you conclude from the data, and why? (c) Give two ways to get an estimate for Bike, and what each one costs.

**A5. Last year's log.** Last year the rule was: *if the bus is not there, walk to work* (−30). Now you wait for the bus.
(a) What does plain Monte Carlo on last year's log estimate? (b) For which states can you reuse last year's returns for the new rule? Why?
(c) You improve the rule once, greedily, on last year's Q-values. Why can't you keep improving with the same log?

**A6. Keep only the matching episodes?** A printer job: each minute you press **Retry** (the job prints with probability 1/2 and the episode ends)
or **Wait** (nothing happens). Each minute costs −1, γ = 1. Your policy π: always Retry. The log was made by b: Retry or Wait, probability 1/2 each.
(a) Show that V_π = −2. (b) Plain Monte Carlo on b's log gives about −4. Why?
(c) A student keeps only the episodes in which b pressed Retry every minute. Show that a k-minute episode of that kind has probability (1/4)^k under b,
and that the kept episodes last 4/3 minutes on average. (d) So the student gets −1.33. Explain in words why keeping only matching episodes favours short ones.

> Self-check: (c) the kept lengths are geometric with p = 3/4.

## Part B · Run it (everyone, 30 min)

Write your prediction **before** each run. A wrong prediction you can explain is worth more than a right guess.

1. **STEP 1–2.** Predict: after 1,000 mornings, which state has the widest interval? Run it. Are the true values inside the intervals?
   By how much does the interval shrink from 100 to 1,000 mornings, and why that factor?
2. **STEP 3.** Predict the order of the states from easy to hard. Run it and explain the order with *visit rate* and *spread*.
   Why does Bus need more than 600 mornings although its value is only "ride, sometimes a jam"?
3. **STEP 4.** Before you run: which step size will be worst for Wait, and why? Run it. Explain every row in one sentence
   (about 100 mornings: Bus gets about 100 updates, Wait about 20).
4. Change `p_jam` to 0.01, then to 0.2. Predict what happens to the SD of Bus and to the mornings needed. Run and compare.
5. **STEP 5.** Run the printer log. Which of the three numbers matches what you computed in A6? Which one estimates V_π?

> Self-check (seeded run): STEP 3 gives Bus ≈ 640, Home ≈ 1,050, Wait ≈ 7,700 mornings, Bike never.
> STEP 4: α = 0.05 gives Wait an error near 16; 1/N(s) gives near 3. STEP 5: −4.00, −1.33, about −2.

## Part C · Your own MDP (feeds Sprint 3)

Use your MDP from Sprint 2, in the same format, and **the policy you found with value iteration**. If your MDP is too big, use a small version (at most 20 states).

1. Change `P`, `POLICY` and `START` in the script. Run STEP 2: estimates and 95% intervals for 10, 100 and 1,000 episodes.
   Is your value-iteration value inside each interval? If not, find out why.
2. Run STEP 3 on your MDP. Before you run it, **predict** the hardest state and say why. Was your prediction right?
3. Run STEP 4 on your two most different states (one frequent, one rare). Which step size would you choose for each?
4. Which states are never (or almost never) visited by your policy? Choose a fix (exploring starts or ε-greedy) and say what it costs.

**Hand in** (portfolio, one page): the interval table, the hard/easy table with your prediction, the step-size result, and the unvisited states with your fix.

## If you are stuck

- **Your MDP has no terminal state?** Monte Carlo needs episodes that end. Stop each episode after a fixed number of steps T, or let it end with a small chance each step
  (e.g. 1 − γ), and say which you chose.
- **No value-iteration answer yet?** Use the commute with your own numbers (other chances, other minutes) for Part C. That counts as a full answer.
- **The code is hard to read?** Do Part A first. `first_visit_returns` is what you did by hand in A1, and `mc_with_step_size` is A2.
- **Ask for feedback at any time.**

## Challenge (extra): re-weighting instead of filtering

In A6 the student threw away the episodes that did not match π. Instead, give **every** episode a weight:
0 if b ever did something π would not do, otherwise w = Π π(a|s) / b(a|s), which is 2^k for a k-minute all-Retry episode.
Then estimate V_π as the average of w·G over **all** of b's episodes.

(a) Why should a long matching episode count more? (Hint: how much rarer is it under b than under π?)
(b) Show that the average of w·G is −2 on average. You may use: Σₖ (1/4)^k · 2^k · (−k) = −2.
(c) In STEP 5 the re-weighted estimate is close to −2, but run it a few times with other seeds: it jumps around, and the largest weight can be in the thousands. Why?
(d) What goes wrong if b *never* presses Retry, although π does?

Argue in your own words. Half a page is enough. This idea is called *importance sampling*; it is beyond the course and will not be asked in a quiz.

