import numpy as np
import torch
import matplotlib.pyplot as plt
import itertools

#Used Claude, it led me to this tutorial: 
#https://e-dorigatti.github.io/math/deep%20learning/2023/06/25/diffusion.html

'''
make_data: returns n tuples that are the x and y values of a test (bimodal with peaks at +/- 2) distribution.

n: int, number of data points to generate

returns array of values
'''
def make_data(n: int = 1000):
  component = np.random.randint(0, 2, size=n)
  data = np.where(component == 0,
                  np.random.normal(-2, 0.3, n),
                  np.random.normal(+2, 0.3, n))
  return data.astype(np.float32).reshape(-1, 1)



'''
diffusion_process: Adds Gaussian noise. This is the forward diffusion step. 

no_steps: Amount of iterations of noise that will be added
start_beta and end_beta: the betas for each iteration will linearly go from the start_beta value
to the end_beta value. 

'''
def diffusion_process(data, no_steps = 100, start_beta = 0.0001, end_beta = 0.02):
  betas = np.linspace(start_beta, end_beta, no_steps)
  
  distributions, samples = [None], [data]
  xt = data
  for t in range(no_steps):
    beta = betas[t]
    q = torch.distributions.Normal(
      np.sqrt(1-beta) * xt, 
      np.sqrt(beta)
    )
    xt=q.sample()

    distributions.append(q)
    samples.append(xt)
  
  return distributions, samples


'''
loss_function: This is the loss function, reference equations (1) and (4) from the paper


'''

def loss_function(forward_distributions, forward_samples, mean_model, variance_model):
  #-logp(x_T) (p at the last step is N(0, 1))
  p = torch.distributions.Normal(
    torch.zeros(forward_samples[0].shape),
    torch.ones(forward_samples[0].shape)
  )
  loss = -p.log_prob(forward_samples[-1]).mean()

  for t in range(1, len(forward_samples)):
    xt = forward_samples[t]
    xt_minusone = forward_samples[t-1]
    #q(x_t | x_t-1)
    q = forward_distributions[t]

    xin = torch.cat(
      (xt, (t / len(forward_samples)) * torch.ones(xt.shape[0], 1)), dim=1
    )

    #p_theta(x(t-1) | x(t))
    mu = mean_model(xin)
    sigma = variance_model(xin)
    p = torch.distributions.Normal(mu, sigma)

    #each term is log (p_theta(x_t-1 | x_t) / q(x_t | x_t-1))
    loss -= torch.mean(p.log_prob(xt_minusone))
    loss += torch.mean(q.log_prob(xt))

  #dividing by length of forward samples because it's expected value
  return loss / len(forward_samples)

def test_forward():
  #forward_step
  NO_STEPS = 1000
  #Right now, I plan on having beta go from 10^-4 to 0.02, arbitrarily like in the Ho (2020) paper
  START_BETA = 0.0001
  END_BETA = 0.02
  _, samples = diffusion_process(torch.tensor(data), NO_STEPS, START_BETA, END_BETA)
  print(np.shape(samples))
  stacked = torch.stack([s.flatten() for s in samples])
  plt.ylim(-5, 5)
  
  for t in stacked.T[:100]:
    plt.plot(t.numpy(), alpha=0.1)
  plt.xlabel('Diffusion time')
  plt.ylabel('Data')
  plt.savefig("forward_diffusion.png")

if __name__ == "__main__":
  #Creates 1000 sinusoidal data points
  data = make_data(1000)
  #plot data as histogram
  plt.hist(data, bins = 10)
  plt.title("Generated Data")
  plt.xlabel("Value")
  plt.ylabel("Frequency")
  plt.savefig("generated_data.png")
  plt.close()

  #test_forward()

  #training step (reverse process)
  NO_STEPS = 1000
  #Right now, I plan on having beta go from 10^-4 to 0.02, arbitrarily like in the Ho (2020) paper
  START_BETA = 0.0001
  END_BETA = 0.02
  
  LEARNING_RATE = 0.01
  WEIGHT_DECAY = 1e-6
  
  TRAINING_STEPS = 1000

  #sample and time step as inputs, output layer is just the mean. 
  hidden_layer_nodes = 2
  mean_model = torch.nn.Sequential(
    torch.nn.Linear(2, hidden_layer_nodes), torch.nn.ReLU(), 
    torch.nn.Linear(hidden_layer_nodes, 1)
  )
  #similar inputs as mean, output layer is variance, which must be positive.
  variance_model = torch.nn.Sequential(
    torch.nn.Linear(2, hidden_layer_nodes), torch.nn.ReLU(), 
    torch.nn.Linear(hidden_layer_nodes, 1), torch.nn.Softplus()
  )

  optimizer = torch.optim.AdamW(
    itertools.chain(mean_model.parameters(), variance_model.parameters()), 
    lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
  )

  loss_history = []
  for e in range(TRAINING_STEPS):
    forward_distributions, forward_samples = diffusion_process(torch.tensor(data), NO_STEPS, START_BETA, END_BETA)

    optimizer.zero_grad()

    loss = loss_function(forward_distributions, forward_samples, 
                         mean_model, variance_model)
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    print("Step ", e, ", Loss: ", f"{loss.item():.4f}")

  plt.close()
  plt.plot(loss_history)
  plt.yscale("log")
  plt.ylabel("Log-loss")
  plt.xlabel("Step")
  plt.savefig("loss_graph.png")

  torch.save(mean_model.state_dict(), "mean_model.pth")
  torch.save(variance_model.state_dict(), "variance_model.pth")
