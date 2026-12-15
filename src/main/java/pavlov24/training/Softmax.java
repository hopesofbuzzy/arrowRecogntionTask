package pavlov24.training;

/**
 * Преобразует логиты выходного слоя в распределение вероятностей классов.
 * Перед экспонентой вычитает максимальный логит; это не меняет softmax,
 * но делает вычисление устойчивее к переполнению.
 */
public final class Softmax {
    /** Запрещает создавать экземпляры класса со статическими вычислениями. */
    private Softmax() { }

    /**
     * Нормирует логиты так, чтобы каждая вероятность была неотрицательной,
     * а сумма вероятностей была равна единице с погрешностью double.
     *
     * @param logits оценки классов до нормировки
     * @return новый массив softmax-вероятностей в том же порядке, что и логиты
     */
    public static double[] probabilities(double[] logits) {
        double[] probabilities = new double[logits.length];
        // DONE: вычислите max(logits), exp(logit - max), сумму и нормируйте.
        // Пока возвращается равномерное распределение.
        double max = Double.NEGATIVE_INFINITY;
        for (double logit : logits) {
            if (logit > max) max = logit;
        }
        // exp(l_i - max) / sum_j(exp(l_j - max))
        double sum = 0;
        for (int i = 0; i < probabilities.length; i++) {
            probabilities[i] = Math.exp(logits[i] - max);
            sum += probabilities[i];
        }
        for (int i = 0; i < probabilities.length; i++) {
            probabilities[i] = probabilities[i] / sum;
        }
        return probabilities;
    }
}
