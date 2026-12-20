package pavlov24.training;

import java.util.Arrays;

/**
 * Базовые вычисления полносвязного слоя без хранения его параметров.
 * Во всех матрицах весов первая размерность соответствует входам,
 * вторая — нейронам слоя: {@code weights[input][neuron]}.
 */
public final class DenseLayerMath {
    /** Запрещает создавать экземпляры класса со статическими вычислениями. */
    private DenseLayerMath() { }

    /**
     * Вычисляет аффинное преобразование {@code z = input * weights + bias}.
     *
     * @param input значения нейронов предыдущего слоя
     * @param weights матрица связей размера {@code input.length × bias.length}
     * @param bias смещение каждого нейрона текущего слоя
     * @return предактивации (логиты) текущего слоя
     */
    public static double[] affine(double[] input, double[][] weights, double[] bias) {
        double[] output = new double[bias.length];
        Arrays.fill(output, 0);
        // DONE: для каждого нейрона верните bias + сумму input[i] * weights[i][neuron].
        for (int neuron = 0; neuron < output.length; neuron++) {
            for (int i = 0; i < input.length; i++) {
                output[neuron] += input[i] * weights[i][neuron];
            }
            output[neuron] += bias[neuron];
        }
        return output;
    }

    /**
     * Добавляет внешнее произведение входа и delta в накопитель градиента весов.
     * Операция соответствует формуле {@code dW[i][j] += input[i] * delta[j]}.
     *
     * @param gradient матрица-накопитель размера {@code input.length × delta.length}; изменяется на месте
     * @param input входные значения связи
     * @param delta производные loss по предактивациям нейронов-получателей
     */
    public static void accumulateWeightGradient(double[][] gradient, double[] input, double[] delta) {
        // DONE: накопите outer product: gradient[i][neuron] += input[i] * delta[neuron].
        for (int i = 0; i < input.length; i++) {
            for (int neuron = 0; neuron < delta.length; neuron++) {
                gradient[i][neuron] += input[i] * delta[neuron];
            }
        }
    }

    /**
     * Передаёт производную loss на предыдущий слой через матрицу весов.
     * Вычисляет {@code propagated[i] = sum_j(delta[j] * weights[i][j])};
     * производную функции активации вызывающий код применяет отдельно.
     *
     * @param delta производные на текущем (выходном для этой матрицы) слое
     * @param weights матрица размера {@code предыдущийСлой × текущийСлой}
     * @return производные, переданные к каждому входу матрицы
     */
    public static double[] propagateDelta(double[] delta, double[][] weights) {
        double[] propagated = new double[weights.length];
        // DONE: propagated[i] = sum_neuron(delta[neuron] * weights[i][neuron]).
        for (int i = 0; i < weights.length; i++) {
            for (int neuron = 0; neuron < delta.length; neuron++) {
                propagated[i] += delta[neuron] * weights[i][neuron];
            }
        }
        return propagated;
    }
}
