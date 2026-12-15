package pavlov24.training;

import java.util.Random;

/**
 * Заполняет матрицы весов начальными значениями из нормального распределения.
 * Масштаб учитывает число входов и выходов слоя, чтобы начальные значения
 * не были слишком велики для последующих активаций.
 */
public final class WeightInitializer {
    /** Запрещает создавать экземпляры класса со статическими операциями инициализации. */
    private WeightInitializer() { }

    /**
     * Заполняет матрицу случайными значениями {@code Gaussian(0, 1) * sqrt(2/(fanIn+fanOut))}.
     * Переданный генератор позволяет воспроизводить начальные веса при одинаковом seed.
     *
     * @param weights матрица, которую нужно заполнить на месте
     * @param fanIn число нейронов предыдущего слоя
     * @param fanOut число нейронов следующего слоя
     * @param random генератор нормальных случайных чисел
     */
    public static void fillGaussian(double[][] weights, int fanIn, int fanOut, Random random) {
        // TODO: scale = sqrt(2 / (fanIn + fanOut)); заполните матрицу
        // через random.nextGaussian() * scale.
        // random уже фикисрован извне
        double scale = Math.sqrt(2.0 / (fanIn + fanOut));
        for (int i = 0; i < weights.length; i++) {
            for (int o = 0; o < weights[i].length; o++) {
                weights[i][o] = random.nextGaussian() * scale;
            }
        }
    }
}
