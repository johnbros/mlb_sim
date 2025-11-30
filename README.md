# MLB Simulation Project

The initial purpose of this project was to determine the feasibility of simulating entire MLB games in a modular fashion using machine learning techniques. The first phase of this was my pitch type model with the goal of demonstrating potential simulation level fidelity with the potential to chain together similar models to create a modular simulation of an entire mlb game and potentially entire mlb seasons. This project builds on top of the database design I did for historical MLB data and uses data ingestion pipelines made possible by that project which can be found at <https://github.com/johnbros/mlb>.

## Key Accomplishments

### Data Pipeline & Database

- **6,818,628 pitches** across **23,155 MLB games** from 2015–2024
- Integrated data from Retrosheet, Statcast, and stadium-proximate weather stations
- Manually mapped **55 stadiums** with latitude, longitude, and field angles relative to true north
- Built custom game state reconstruction validated through:
  - Score alignment verification between Retrosheet event logs and Statcast final scores
  - Manual verification of ~250 games confirming base state accuracy, out counts, and score state
- Implemented timestamp interpolation for missing pitch data using known timing patterns and resume times for suspended games

### Model Architecture

- **LSTM neural network** with learned player embeddings designed for sequential pitch prediction
- Multi-dimensional embedding system capturing:
  - **Player context**: Pitcher (64-dim), Batter (24-dim), Catcher (16-dim), Base Runners (8-dim each)
  - **Pitch context**: Prior pitch type, outcome, and zone location
  - **Game state**: Count, outs, score differential, inning, handedness matchups
- Adaptive masking strategy to handle unknown pitch types and rare situations (e.g., position players pitching)
- Temperature-scaled softmax with entropy regularization for improved calibration

### Model Performance

- **42.4% top-1 accuracy** on rolling year-over-year test (beating naive fastball-only prediction by 8-9%)
- **69.28% top-2 accuracy** (beating naive top-2 prediction by ~20%)
- **Expected Calibration Error (ECE) of 2.65%** after temperature scaling
- Test methodology: Train through year Y-1, test on year Y, continue training—ensuring no information leakage across 6 million pitch test/train splits

### Technical Challenges Solved

1. **Infinite loss problem**: Developed partial masking strategy to handle situations where randomly initialized embeddings for unknown players would predict zero probability for all valid pitch types
2. **Pitch type classification evolution**: Handled Statcast's changing classification system (e.g., sweeper/slurve introduction in 2017)
3. **Hidden state management**: Proper LSTM state resets on pitcher substitutions with gradient accumulation across pitch sequences

## Approach

For about 2 weeks following the 'completion' of my database I read a lot of the literature about different predictive methods that have been applied to baseball and the problems they aim to solve, and although the goal of my project was a bit different than existing literature there is a lot of good ideas that I did reuse when I finally started to implement my model. There is a few planned stages, completed currently is the pitch type model to see iterations and process of that can be found under pitch_type_model/README.md + pitch_type_model/cold_start/README.md. For a brief overview, the model I used was a LSTM neural network and evaluated the model based on it's calibration vs actual distributions. For example, in situations where the model says 40% fastball do we actually see 40% fastball.

## Results

Below is some of the calibration curves I plotted from the cold start model. I called it cold start because all player embeddings start as a randomly initialized vector and at a later point I wanted to start them in informed states so that they are just being fine tuned and the model can come to convergence easier. The curves over the withheld 2024 test season had quite good results which showed me that over an entire future season it was quite good at predicting general trends. When the problem was focused onto specific 'known' players performance did slightly suffer but not by much and I saw similar results. Unknown players remained the issue even though I was masking out pitch types we knew the pitcher wouldn't throw the distribution they were thrown just hadn't been learned and it couldn't always generalize well. When tested within the same season(trained first half test second half) the model generalized rookie pitchers much better than when I withheld the entire season. Even better performance was actually when I would train on a 2 weeks then test on the third then continue to train and test in that process the withheld testing results were quite promising.

![Fastball](cold_start_2024.png)
![Curveball](cold_start_2024-1.png)
![Cutter](cold_start_2024-2.png)
![Slider](cold_start_2024-3.png)
![Sweeper](cold_start_2024-4.png)
![Sinker](cold_start_2024-5.png)

## What's Next?

The next steps are interesting cause theres a few different directions, I would like to explore the rookie pitcher generalization because it's a challenging problem. I also would like to look into how weather impacts pitcher decision making but in all honesty the results of this model would theoretically be good enough to proceed onto a secondary model in the chain such as pitch location and start to experiment with that and that could also be a interesting avenue to work on some new aspect of the game. Theres some computer vision work that could be done with pose estimation and location drift to try and pick up on pitcher fatigue and maybe detecting manager pulling patterns. There is so much strategy involved in baseball and everything happens in a slightly different way that there really is a ton of possibilities for machine learning analysis in this sport.

### Planned Directions

- **Rookie pitcher generalization**: Exploring techniques to better predict pitch distributions for pitchers with limited historical data
- **Weather impact analysis**: Investigating how environmental factors influence pitcher decision-making using collected weather station data
- **Pitch location model**: Building the next module in the simulation chain to predict where pitches will be thrown
- **Fatigue detection**: Computer vision work with pose estimation to identify pitcher fatigue patterns
- **Manager behavior modeling**: Pattern detection for bullpen decisions and pitcher substitutions
