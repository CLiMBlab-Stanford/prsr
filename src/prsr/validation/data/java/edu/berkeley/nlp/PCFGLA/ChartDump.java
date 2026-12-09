// Dump a saved Berkeley grammar and, optionally, what CoarseToFineMaxRuleParser does with it,
// for checking prsr's chart parser.
// Usage: ChartDump GRAMMAR.gr OUT [SENTENCES]
//   OUT          the grammar, as OneStep.dump writes it
//   OUT.closure  each unary rule (UD: the grammar's own, UA: added by the unary closure), and the
//                closed sum (CS, with the intermediate category) and Viterbi (CV) unary rules
//   OUT.parses   for each sentence (one per line, tokens separated by spaces), the substates left
//                after the pre-parses (A start end category bits), the max-rule score, the log
//                likelihood, and the tree, with the parser's default options
package edu.berkeley.nlp.PCFGLA;

import edu.berkeley.nlp.syntax.Tree;
import edu.berkeley.nlp.util.Numberer;
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.util.*;

public class ChartDump {
  public static void main(String[] args) throws Exception {
    ParserData pData = ParserData.Load(args[0]);
    Numberer.setNumberers(pData.getNumbs());
    Grammar g = pData.getGrammar();
    SophisticatedLexicon lex = (SophisticatedLexicon) pData.getLexicon();
    Numberer tags = Numberer.getGlobalNumberer("tags");
    short[] n = g.numSubStates;
    PrintWriter out = new PrintWriter(args[1] + ".closure", "UTF-8");
    for (short p = 0; p < n.length; p++) {
      Set<UnaryRule> closed = Collections.newSetFromMap(new IdentityHashMap<UnaryRule, Boolean>());
      closed.addAll(Arrays.asList(g.getClosedSumUnaryRulesByParent(p)));
      for (UnaryRule r : g.getUnaryRulesByParent(p))
        out.println((closed.contains(r) ? "UA " : "UD ") + p + " " + r.childState + scores(r, n));
      for (UnaryRule r : g.getClosedSumUnaryRulesByParent(p))
        out.println("CS " + p + " " + r.childState + " " + g.getUnaryIntermediate(p, r.childState) + scores(r, n));
      for (UnaryRule r : g.getClosedViterbiUnaryRulesByParent(p))
        if (r.childState != p) out.println("CV " + p + " " + r.childState + scores(r, n));
    }
    out.close();
    OneStep.dump(args[1], g, lex, tags, Double.NaN);
    if (args.length < 3) return;
    CoarseToFineMaxRuleParser parser =
        new CoarseToFineMaxRuleParser(g, lex, 1.0, -1, false, false, false, false, false, false, true);
    parser.binarization = pData.getBinarization();
    PrintWriter parses = new PrintWriter(args[1] + ".parses", "UTF-8");
    BufferedReader input = new BufferedReader(new InputStreamReader(new FileInputStream(args[2]), "UTF-8"));
    String line;
    int index = 0;
    while ((line = input.readLine()) != null) {
      List<String> sentence = Arrays.asList(line.trim().split("\\s+"));
      parses.println("S " + index++ + " " + sentence.size());
      Tree<String> tree = parser.getBestConstrainedParse(sentence, null, null);
      int length = sentence.size();
      for (int start = 0; start < length; start++)
        for (int end = start + 1; end <= length; end++)
          for (int state = 0; state < n.length; state++) {
            if (!parser.allowedStates[start][end][state]) continue;
            boolean[] bits = parser.allowedSubStates[start][end][state];
            StringBuilder b = new StringBuilder();
            for (int s = 0; s < n[state]; s++) b.append(bits == null || bits[s] ? '1' : '0');
            parses.println("A " + start + " " + end + " " + state + " " + b);
          }
      double score = tree.getChildren().isEmpty() ? Double.NEGATIVE_INFINITY : parser.getModelScore(tree);
      double ll = tree.getChildren().isEmpty() ? Double.NEGATIVE_INFINITY : parser.getLogLikelihood();
      Tree<String> plain = TreeAnnotations.unAnnotateTree(tree, false);
      String text = plain.getChildren().isEmpty() ? "(())" : plain.getChildren().get(0).toString();
      parses.println("P " + score + " " + ll + " " + text);
    }
    parses.close();
  }

  static String scores(UnaryRule r, short[] n) {
    StringBuilder b = new StringBuilder();
    double[][] sc = r.getScores2();
    for (int c = 0; c < n[r.childState]; c++) b.append(OneStep.vec(sc[c], n[r.parentState]));
    return b.toString();
  }
}
