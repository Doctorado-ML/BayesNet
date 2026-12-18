// WekaAnDE.java -- fits the A1DE or the A2DE of Weka (package AnDE 1.2.1, by
// N. Zaidi) with its default options (-F 1 -M 1.0: frequency limit 1, m-estimate
// with m = 1, no subsumption resolution, no weighting) on a discretized fold in
// ARFF and writes the class distribution of every test instance.
//
// It is not part of the test suite: tests/weka/generate.sh runs it to write the
// reference values of tests/data/weka. Adapted from tests/WekaA1DE.java and
// tests/WekaA2DE.java of the BoostA2DE experiment audit.
//
// With a number of features as the last argument only the first ones are kept:
// the A1DE of one feature is a SPODE without children and the A2DE of two a
// SP2DE without children, so what they answer is the root of the model alone.
//
// With a frequency limit after it, that limit replaces the default of 1 (-F):
// a superparent takes part only if its value appears in at least that many
// training instances, and with none left the A1DE answers naive Bayes.
//
// usage: java WekaAnDE a1de|a2de train.arff test.arff out.json [features [limit]]
//        (features 0: all of them)
import java.io.PrintWriter;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.bayes.AveragedNDependenceEstimators.A1DE;
import weka.classifiers.bayes.AveragedNDependenceEstimators.A2DE;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

public class WekaAnDE {
    public static void main(String[] a) throws Exception {
        Instances train = DataSource.read(a[1]), test = DataSource.read(a[2]);
        if (a.length > 4 && Integer.parseInt(a[4]) > 0) {
            for (int j = train.numAttributes() - 2; j >= Integer.parseInt(a[4]); j--) {
                train.deleteAttributeAt(j);
                test.deleteAttributeAt(j);
            }
        }
        train.setClassIndex(train.numAttributes() - 1);
        test.setClassIndex(test.numAttributes() - 1);
        AbstractClassifier clf = a[0].equals("a1de") ? new A1DE() : new A2DE();
        if (a.length > 5) clf.setOptions(new String[] { "-F", a[5], "-M", "1.0" });
        clf.buildClassifier(train);
        StringBuilder sb = new StringBuilder("{\"options\":\"" + String.join(" ", clf.getOptions()) + "\",\"proba\":[");
        for (int i = 0; i < test.numInstances(); i++) {
            double[] d = clf.distributionForInstance(test.instance(i));
            sb.append(i > 0 ? "," : "").append("[");
            // Double.toString gives the shortest text that reads back as the same double
            for (int c = 0; c < d.length; c++) sb.append(c > 0 ? "," : "").append(Double.toString(d[c]));
            sb.append("]");
        }
        sb.append("]}");
        try (PrintWriter w = new PrintWriter(a[3])) { w.print(sb.toString().replace("NaN", "null")); }
    }
}
