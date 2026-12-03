# Video script

One script for the whole video, one block per slide of `docs/slides/EmberAlert_slides.pptx`. The quoted lines are the
words spoken. `[click]` marks where the speaker advances the animation. `docs/slides/build_deck.py` copies each block
into the speaker notes of its slide, so rebuild the deck after editing this file. `docs/video/timing.py` checks the
timing.

Speakers (five blocks, each one person, no switching inside a block):

| Block | Slides | Speaker |
|---|---|---|
| Problem and goals | 1 to 4, then 22 to 23 | Navjot |
| Data and workflow | 5 to 8 | Satyam |
| Models | 9 to 12 | Jubayer |
| Results | 13 to 16 | Iesrat |
| Impact, changes and answer | 17 to 21 | Nikita |

## Slide 1: EmberAlert
- Speaker: Navjot
- Time: 0:09
- Animation: none
- Emphasize: the question in the subtitle
> "Hi, we're Group 12, and this is EmberAlert. Our question: can we predict which new Alberta wildfires will become large?"

## Slide 2: 3.3% of fires burn 99.7% of the area
- Speaker: Navjot
- Time: 0:27
- Animation: click 1 shows the fires bar, click 2 the area bar, click 3 the decision flow
- Emphasize: 3.3 percent and 99.7 percent
> "[click] Only 3.3 percent of Alberta wildfires become large. [click] But those fires burn 99.7 percent of the area. [click] When a fire is reported, a crew makes a first assessment, and then a duty officer at Alberta Wildfire decides how many resources to send. That decision comes early, with little information. It's the one we want to help with."

## Slide 3: Two questions guide this project
- Speaker: Navjot
- Time: 0:27
- Animation: click 1 shows question 1, click 2 shows question 2
- Emphasize: "at the first assessment" and "1 fire in 10"
> "[click] We asked two questions. First: at the first assessment, can we tell which fires will become large? Large means size class D or E, so over 40 hectares. [click] Second: crews can only follow up about one fire in ten. If we flag the ten percent of fires with the highest scores, how many of the large fires do we catch?"

## Slide 4: Three targets decide whether the model succeeds
- Speaker: Navjot
- Time: 0:28
- Animation: one click for each target, a fourth for our extra target
- Emphasize: the three targets, and that the fourth is ours
- Hand-over: Satyam starts the data section
> "[click] The proposal set three targets. First, the model should beat fire size alone on average precision. [click] Second, it should find clearly more large fires than size alone in the top ten percent. [click] Third, it should find about eighty percent of the large fires there. [click] We added a fourth target ourselves: sixty-five percent in the top five percent. Satyam will take you through the data."

## Slide 5: Large fires are rare: 932 of 27,828 Alberta fires
- Speaker: Satyam
- Time: 0:27
- Animation: click 1 shows the fire count, click 2 wipes in the size classes, click 3 shows the large count. Morph transition into slide 6
- Emphasize: 932 large fires
> "[click] Our data is the Government of Alberta wildfire record from 2006 to 2025. That's 27,828 fires, one row per fire. [click] Each fire ends up in a size class, A to E. [click] We call a fire large if it ends up in D or E, over 40 hectares. That's 932 fires, or 3.3 percent."

## Slide 6: Two challenges: rare large fires and missing values
- Speaker: Satyam
- Time: 0:32
- Animation: the 3.3 percent card is already on screen after the Morph. Click 1 the accuracy line, click 2 fuel type, click 3 weather, click 4 the closing note
- Emphasize: accuracy is the wrong measure here
> "We have two challenges. Large fires are rare. [click] If we always guessed small, we'd be 96.7 percent accurate and still never find a large fire. [click] Second, missing values. Fuel type is missing for 27.9 percent of fires. [click] All the weather fields are missing together for 10.2 percent. [click] None of those became large, so a gap may itself be a clue. We handle missing values inside each pipeline."

## Slide 7: Only what is known at the first assessment is allowed
- Speaker: Satyam
- Time: 0:32
- Animation: click 1 the named and unnamed rates, click 2 dropped columns, click 3 unused columns, click 4 features kept
- Emphasize: the name arrives too late
> "[click] We can only use what is known at the first assessment. A fire usually gets a name later, once it's serious. 65.3 percent of the 559 named fires were large, against 2.1 percent of the 27,269 unnamed ones. That's too late to be useful. [click] We dropped 24 columns for similar reasons. [click] Nine more we don't use. [click] That leaves 18 features, nine categorical and nine numeric."

## Slide 8: Every model follows the same workflow
- Speaker: Satyam
- Time: 0:27
- Animation: one click for each of the six steps, then one for the note
- Emphasize: the test set is used once
- Hand-over: Jubayer starts the models
> "[click] Every model follows the same steps. We build 18 features. [click] We set aside a 20 percent test set. [click] Filling, encoding and scaling happen inside the pipeline. [click] We tune with five-fold cross-validation on the training data. [click] We set the alert cutoff from training scores. [click] And we score the test set once. [click] That keeps it honest. Jubayer will start with the baselines."

## Slide 9: Fire size alone already beats a dummy
- Speaker: Jubayer
- Time: 0:31
- Animation: click 1 the table, click 2 the importance number
- Emphasize: 0.519 and 0.444 are different evaluations
> "[click] First, baselines, to see what the other features add. A dummy model scores 0.033 average precision. A model that only knows fire size scores 0.519 in cross-validation on the training data, and 0.444 on the test set. Those are two different evaluations, so the numbers differ. [click] Fire size is also the strongest feature. Shuffling it drops the score by 0.32."

## Slide 10: Linear models are readable; trees are flexible
- Speaker: Jubayer
- Time: 0:24
- Animation: click 1 the linear column, click 2 the tree column
- Emphasize: readable versus flexible
> "We used four kinds of models. [click] Logistic Regression and Linear SVC are linear. They draw one straight boundary, and you can read their coefficients. [click] Random Forest and Gradient Boosting are tree models. They split on one feature, then another, so they can pick up interactions. For example, wind might matter more for some fuel types."

## Slide 11: Kernel and neighbour models compare similar fires
- Speaker: Jubayer
- Time: 0:21
- Animation: click 1 the kernel column, click 2 the neighbour column
- Emphasize: both models need scaled numbers
> "[click] The RBF SVC draws a curved boundary. C sets how strict it is, and gamma sets how local it is. [click] k-nearest neighbours looks at the 51 most similar past fires and uses the share that were large. Both need scaled numbers, and k-NN doesn't use class weights."

## Slide 12: All six models were tuned the same way
- Speaker: Jubayer
- Time: 0:20
- Animation: click 1 the table, click 2 the method note
- Emphasize: same method for every model
- Hand-over: Iesrat presents the results
> "[click] We tuned all six models the same way. These are the settings that won. [click] Each search used five-fold cross-validation on the training data, scored by average precision. The SVC is slow, so we searched it on a quarter of the rows. Iesrat will show the results."

## Slide 13: Four models score within 0.011 AP of each other
- Speaker: Iesrat
- Time: 0:26
- Animation: click 1 wipes in the two baselines, click 2 the six full models, click 3 the top-four bracket
- Emphasize: the gap between the top four
> "[click] These are the test results. Size alone scores 0.444, and the dummy 0.033. [click] All six full models do better. Gradient Boosting is highest at 0.610. [click] But the top four are within 0.011 of each other. With only 186 large fires in the test set, that's a small gap."

## Slide 14: No clear winner: the order keeps changing
- Speaker: Iesrat
- Time: 0:32
- Animation: click 1 the table, click 2 the caution box
- Emphasize: chosen using the test set
> "[click] So is Gradient Boosting the winner? Not really. It's first on the test set. In cross-validation on the training data, Linear SVC is first and Gradient Boosting is fifth of six. On the 2022 to 2025 fires, it's fifth again. [click] We also picked it using the test set, so 0.610 is a bit optimistic. We see these models as similar. Logistic Regression is simpler and almost as good."

## Slide 15: A 10% budget finds 83% to 87% of large fires
- Speaker: Iesrat
- Time: 0:24
- Animation: click 1 the chart, click 2 the Gradient Boosting number, click 3 the size-only number
- Emphasize: 87.1 percent against 74.7 percent
> "[click] Now the follow-up budget. If crews follow up the top ten percent of fires, the six full models find 83 to 87 percent of the large fires. [click] Gradient Boosting finds 87.1 percent. The 95 percent interval is 82.0 to 91.6. [click] Size alone finds 74.7 percent."

## Slide 16: Gradient Boosting meets all three proposal targets
- Speaker: Iesrat
- Time: 0:30
- Animation: one click for each of the four targets
- Emphasize: a gain over size alone, not over the other models
- Hand-over: Nikita explains what this means in practice
> "[click] Target one: average precision 0.610 against 0.444 for size alone. [click] Target two: at ten percent we find 87.1 percent against 74.7, and the intervals don't overlap. [click] Target three: above eighty percent. [click] And our extra target, at 68.8 percent. All of these are gains over size alone, not over the other models. Nikita will explain what it means."

## Slide 17: What a 10% budget could mean in an average year
- Speaker: Nikita
- Time: 0:31
- Animation: click 1 the matrix, click 2 alerts a year, click 3 found, click 4 false alarms, click 5 missed and the note
- Emphasize: these are estimates
> "[click] Here's the ten percent budget on the test set. We flag 557 fires, find 162 of the 186 large ones, miss 24, and raise 395 false alarms. [click] In an average year, about 1,391 fires, that's about 139 alerts. [click] About 40 are large fires. [click] About 99 are false alarms. [click] And about 6 large fires are missed. These are estimates, not results from real use."

## Slide 18: Four changes to our methods, each with a reason
- Speaker: Nikita
- Time: 0:32
- Animation: one click for each change
- Emphasize: each change has a reason
> "[click] Four changes from the proposal. We removed the cause feature: an audit showed it changed average precision by under 0.01, and it could leak the outcome. [click] We added a Linear SVC, to see if the linear model matters. [click] We added a 2022 to 2025 test, because fire seasons cluster in time. [click] And we tuned the SVC on a quarter of the rows, because full tuning was too slow."

## Slide 19: One extra target and three things we did not deliver
- Speaker: Nikita
- Time: 0:22
- Animation: one click for each of the four rows
- Emphasize: we say plainly what we did not deliver
> "[click] We added a stricter target: five percent. The best model meets it. [click] We didn't compute F1. [click] We drew a confusion matrix for the best model only. [click] And we set no false-alarm limit, because we have no cost figures. We report 2.44 false alarms per large fire instead."

## Slide 20: Are our results good enough?
- Speaker: Nikita
- Time: 0:03
- Animation: none
- Emphasize: ask the question, pause
> "So, are our results good enough?"

## Slide 21: Useful as a decision aid, not yet a dispatch rule
- Speaker: Nikita
- Time: 0:33
- Animation: click 1 statistical, click 2 operational, click 3 practical
- Emphasize: yes, partly, not yet
- Hand-over: Navjot closes
> "[click] Statistically, yes: 0.610 against 0.444, and all three targets met, though the top four are very close. [click] Operationally, partly: about 87 percent of large fires at a ten percent budget, but about 99 false alarms and 6 misses a year. [click] Practically, not yet: no cost figures, one province, 186 large test fires, and a ranking that changes. So it's a decision aid, not a dispatch rule. Navjot will wrap up."

## Slide 22: What we found and what comes next
- Speaker: Navjot
- Time: 0:17
- Animation: click 1 answer one, click 2 answer two, click 3 next steps
- Emphasize: the two answers
> "[click] To sum up: our features beat fire size alone, 0.610 against 0.444. [click] A ten percent budget finds about 87 percent of large fires. [click] Next, we'd test on new fire seasons and add cost figures."

## Slide 23: Thank you
- Speaker: Navjot
- Time: 0:01
- Animation: none
- Emphasize: none
> "Thank you."
