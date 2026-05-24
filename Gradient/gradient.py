from numpy import *
import matplotlib.pyplot as plt

def compute_error_for_line_given_points(b, m, points):
    totalError = 0
    for i in range(0, len(points)):
        x = points[i, 0]
        y = points[i, 1]

        totalError += (y - (m*x + b))**2
    
    return totalError / float(len(points))

def gradient_descent_runner(points, starting_b, starting_m, learning_rate, num_iterations):
    b = starting_b
    m = starting_m

    for i in range(num_iterations):
        b,m = step_gradient(b, m, array(points), learning_rate)
    
    return(b, m)

def step_gradient(current_b,current_m, points, learning_rate):
    b_gradient = 0
    m_gradient = 0

    n = float(len(points))

    for i in range(0, len(points)):
        x = points[i, 0]
        y = points[i, 1]

        b_gradient += -(2/n)* (y-((current_m * x) + current_b))
        m_gradient += -(2/n) * x * (y-((current_m * x)+ current_b))

    new_b = current_b - (learning_rate * b_gradient)
    new_m = current_m - (learning_rate * m_gradient)
    return(new_b, new_m)
def run():

    points = genfromtxt('data.csv', delimiter=',')

    learning_rate = 0.0001

    initial_b = 0
    initial_m = 0
    num_iteration = 1000

    print ('starting gradient descent at b = {0}, m = {1}, error = {2}'.format(initial_b, initial_m, compute_error_for_line_given_points(initial_b, initial_m, points)))
    [b, m] = gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iteration)

    print('ending gradient descent after {0} iterations at b = {1}, m = {2}, error = {3}'.format(num_iteration,b,m,compute_error_for_line_given_points(b,m,points)))

    x = points[:,0]
    y = points[:,1]

    plt.scatter(x, y)

    # Regression line
    predicted_y = m*x + b

    plt.plot(x, predicted_y)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Gradient Descent Linear Regression')

    plt.show()

if __name__ == '__main__':
    run()
