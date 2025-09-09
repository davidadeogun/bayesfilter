import numpy as np

import matplotlib.pyplot as plt



class BayesFilter:

    def __init__(self):

        #Initialize the Bayes Filter with:

        # State definitions

        #Initial Belief state

        #Transition model

        #Measurement model



        #Defines states: P0, P1, P2, P3

        self.states = ['P0', 'P1', 'P2', 'P3']



        #stores the number of the states for later use

        self.num_states = len(self.states)



        #Initialize belief state: the robot starts at P) with probability of 1.0

        self.belief = np.array([1.0, 0.0, 0.0, 0.0])



        #Defines the transition mdodel for control input "u_t=1"

        #each row represents the probability distribution of moving from a state to another

        #and each column represents the probability of moving to a state

        self.transition_model = np.array([

            [0.2, 0.7, 0.1, 0.0], #from P0: 20% stay, 70% move to P1, 10% move to P2

            [0.0, 0.2, 0.7, 0.1], #from P1: 20% stay in P1, 70% move to P2, 10% move to P3

            [0.0, 0.0, 0.3, 0.7], #from P2: 20% stay in P2, 70% move to P3, 

            [0.0, 0.0, 0.0, 1.0]  #from P3: 100% stay in P3 with no further forward or backward move

        ])



        #defines the measurement model: P(z_t | x_t)

        #for walls (P0, P2)" P(wall) = 0.75, p(door) = 0.25"

        #door (P1, P3): p(wall)=0.30,  p(door)=0.70"

        self.measurement_model = {

            'wall': np.array([0.75, 0.30, 0.75 , 0.30]), #prob of measuring wall in each state

            'door': np.array([0.25, 0.70, 0.25 , 0.70]) #prob of measuring door in each state

        }



    def prediction_step(self, u_t=1):

            #performs the prediction step of the Bayes filter

            #calculates the prior belief (bel_bar) based on the transition model and current belied

            

            #RETURNS

            #numpy.array: Prior belief distribution(bel_bar)



            if u_t == 1:

                bel_bar = np.zeros(self.num_states)  #initializes prior belief with zeros



                #calculate new belief for each previous state

                for i in range(self.num_states):

                    #for each next state j

                    for j in range(self.num_states):

                        #add the probability of transitioning from state i to state j multiplied by the current belief of being in state i

                        bel_bar[j] += self.transition_model[i,j] * self.belief[i]

                return bel_bar

            else:

                #for other controls inputs, we would need to define appropriate models

                print(f"Warning: No transition model defined for u_t = {u_t}")

                #return a copy of the current belief as fallbac

                return self.belief.copy()

            

    def correction_step(self, bel_bar, measurement):

            #checks if the measurement is valid

            if measurement in self.measurement_model:

                #gets the measurement prob for the given measurement
                # Gets the vector of p(z_t | x_t) for this measurement

                measurement_probs = self.measurement_model[measurement]

            else:

                print(f"warning: Unknown measurement '{measurement}'")

                return bel_bar #returns the prior belief unchanged

            

            #calculate unnormalized beliefL bel_bar * P(z_t | x_t)

            unnormalized_bel =  bel_bar * measurement_probs



            #calculates normalization constant n = 1 / sum(...)
            total = np.sum(unnormalized_bel)
            if total == 0:
                bel = np.ones(self.num_states) / self.num_states
            else:
                eta = 1.0 / total
                bel = eta * unnormalized_bel  #normalizes to sum=1
            return bel

            


        

    def udpate(self, u_t, measurement):

            #completes Bayes filter update with control and measurement

            #combines prediction and correction steps

            #Args; u_T(int): control input     / measurement(str): sensor measurement
            #prediction step is to calculate prior belief based on motion model
            bel_bar = self.prediction_step(u_t)   #Step1: motion update

            #correction self: Updates the belief based on measurement
            self.belief = self.correction_step(bel_bar, measurement)  #step 2: measurement update
            return self.belief
        

        #Visualization
    def plot_belief(self, step, bel_bar=None):
            #plots probability distribution over states
            fig, ax = plt.subplots(figsize=(10, 6))
            x_pos = np.arange(self.num_states)
            width = 0.35

            if bel_bar is not None:
                ax.bar(x_pos - width/2, bel_bar, width, label='bel_bar (prior)', alpha=0.7)
                ax.bar(x_pos + width/2, self.belief, width, label='bel (posterior)', alpha=0.7)
                ax.legend()

            else:
                ax.bar(x_pos, self.belief, width, label='bel')
            
            ax.set_xlabel('State')
            ax.set_ylabel('Probability')
            ax.set_title(f'Belief Distribution at Step {step}')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(self.states)
            ax.set_ylim(0, 1)
            plt.tight_layout()
            plt.savefig(f'belief_step{step}.png')
            plt.close()

    def print_belief(self, step, bel_bar=None):
            #prints belief in text form
            print(f"\nStep {step}:")
            if bel_bar is not None:
                print("bel_bar: ", end="")
                for i, state in enumerate(self.states):
                    print(f"{state}={bel_bar[i]:.4f} ",end="")
                print()
            print("bel: ", end="")
            for i, state in enumerate(self.states):
                print(f"{state}={self.belief[i]:.4f} ", end="")
            print()

def main():
    bf = BayesFilter()  #creates an instance of teh BayesFilter class

    #Step 0: initial belief before any update
    bf.print_belief(0)  #print initial belief
    bf.plot_belief(0)   #plot initial belief

    #step1: control u_t=1, measurement ='door'
    u_t = 1  #control input: move forward
    measurement = 'door'  #sensor measurement
    bel_bar = bf.prediction_step(u_t)   #performs prediction step to get prior belief
    bf.belief = bf.correction_step(bel_bar, measurement)  #performs correction step to update belief based on measurement
    bf.print_belief(1, bel_bar)
    bf.plot_belief(1, bel_bar)


    #step 2 :control u_t=1, measurement='wall'
    u_t=1
    measurement = 'wall'
    bel_bar = bf.prediction_step(u_t)
    bf.belief = bf.correction_step(bel_bar, measurement)
    bf.print_belief(2, bel_bar)
    bf.plot_belief(2, bel_bar)

    #interactive loop
    print(f"Interactive mode: type wall , door or exit")
    step =3
    while True:
        user_input = input(f"\nStep {step}: Enter measurement (wall or door) or exit: ").strip().lower()
        if user_input == 'exit':
            break
        elif user_input in ['wall', 'door']:
            u_t = 1
            measurement = user_input
            bel_bar = bf.prediction_step(u_t)  #performs prediction step
            bf.belief = bf.correction_step(bel_bar, measurement)
            bf.print_belief(step, bel_bar)
            bf.plot_belief(step, bel_bar)
            step += 1
        else:
            print("invalid input")

if __name__ == "__main__":
    main()
    











 