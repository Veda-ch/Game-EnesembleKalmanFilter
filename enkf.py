# import ray
# import numpy as np

# @ray.remote
# class Particle:
#     def __init__(self, position):
#         self.position = np.array(position)

#     def predict(self, velocity, noise_std=0.1):
#         noise = np.random.normal(0, noise_std, 2)
#         self.position += velocity + noise
#         return self.position

#     def update(self, observation, update_strength=0.2):
#         innovation = observation - self.position
#         self.position += update_strength * innovation
#         return self.position

#     def get_position(self):
#         return self.position

# class EnsembleKalmanFilter:
#     def __init__(self, N=20, init_pos=(5, 5), obs_noise=0.3):
#         ray.init(ignore_reinit_error=True)
#         self.N = N
#         self.obs_noise = obs_noise
#         init_particles = [np.array(init_pos) + np.random.normal(0, 0.5, 2) for _ in range(N)]
#         self.particles = [Particle.remote(p) for p in init_particles]
#         self.prev_estimate = np.mean(init_particles, axis=0)

#     def predict(self):
#         velocity = self.prev_estimate - self.estimate()
#         tasks = [p.predict.remote(velocity) for p in self.particles]
#         positions = ray.get(tasks)
#         self.prev_estimate = np.mean(positions, axis=0)

#     def update(self, observation):
#         tasks = [p.update.remote(observation) for p in self.particles]
#         positions = ray.get(tasks)
#         self.prev_estimate = np.mean(positions, axis=0)

#     def estimate(self):
#         positions = ray.get([p.get_position.remote() for p in self.particles])
#         return np.mean(positions, axis=0)

#     def get_ensemble(self):
#         return ray.get([p.get_position.remote() for p in self.particles])


import numpy as np

class EnsembleKalmanFilter:
    def __init__(self, N=20, init_pos=(5, 5), obs_noise=0.3):
        self.N = N  # Number of particles
        self.ensemble = np.array([
            np.array(init_pos) + np.random.normal(0, 0.5, 2) for _ in range(N)
        ])
        self.obs_noise = obs_noise
        self.prev_estimate = np.mean(self.ensemble, axis=0)

    def predict(self):
        # Predict movement with some noise and drift
        velocity = self.prev_estimate - self.estimate()  # Estimate velocity
        noise = np.random.normal(0, 0.1, self.ensemble.shape)
        self.ensemble += velocity + noise

    def update(self, observation):
        for i in range(self.N):
            innovation = observation - self.ensemble[i]
            self.ensemble[i] += 0.2 * innovation
        self.prev_estimate = self.estimate()

    def estimate(self):
        return np.mean(self.ensemble, axis=0)

    def get_ensemble(self):
        return self.ensemble
